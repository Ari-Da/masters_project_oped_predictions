"""Corpus cut: does an op-ed reference at least one specific news event from the year before it ran?
One gemma call per op-ed, bodies read from the DB. Read-only. Run on the server:
  python recent_filter.py <usable_v1.jsonl> <out.jsonl> [ids_file] [model] [concurrency]
ids_file (one article id per line) restricts the run, e.g. to the 20 pilot op-eds.
"""
import asyncio
import json
import os
import re
import sys
from typing import Literal

import psycopg
from pydantic import BaseModel, Field
from pydantic_ai import Agent, PromptedOutput

from perspectives.common.agent_model import build_model
from perspectives.common.config import AgentModelConfig, ProviderConfig, load_config_from_env

usable_path, out_path = sys.argv[1:3]
ids_file = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
MODEL = sys.argv[4] if len(sys.argv) > 4 else "gemma4:31b-cloud"
CONC = int(sys.argv[5]) if len(sys.argv) > 5 else 3


class Verdict(BaseModel):
    recent_news: Literal["yes", "no"] = Field(
        description="yes if the piece refers to at least one specific news event from the 12 months before it ran")
    examples: list[str] = Field(description="up to three of those events, a few words each; empty if none")


INSTRUCTIONS = (
    "You read an opinion piece and its publication date. Decide whether it refers to at least one specific "
    "real-world news event from the 12 months before that date: something that happened or was announced that "
    "news reporting would cover (a vote, ruling, deal, strike, election result, poll, report, public statement, "
    "policy announcement). General trends, the writer's own arguments, hypotheticals, and events older than 12 "
    "months do not count. Anniversaries of old events do not count unless the piece also refers to a recent one.")
agent = Agent(build_model(AgentModelConfig(provider="ollama", ollama=ProviderConfig(model=MODEL, max_tokens=4096))),
              output_type=PromptedOutput(Verdict), instructions=INSTRUCTIONS, retries=2)
_MD = re.compile(r"!?\[[^\]]*\]\([^)]*\)|https?://\S+")


async def judge(sem, u, body):
    text = "\n".join(ln.strip() for ln in _MD.sub("", body).split("\n") if len(ln.split()) >= 8)
    prompt = f"PUBLISHED: {u['published_at'][:10]}\nTITLE: {u['title']}\n\n{text[:20000]}"
    async with sem:
        for attempt in range(3):
            try:
                v = (await agent.run(prompt)).output
                return {"article_id": u["article_id"], "recent_news": v.recent_news, "examples": v.examples}
            except Exception as e:
                print(f"  retry {attempt + 1} {u['article_id']}: {str(e)[:120]}", flush=True)
                await asyncio.sleep(10 * (attempt + 1))
    return {"article_id": u["article_id"], "recent_news": "error", "examples": []}


async def main():
    usable = [json.loads(line) for line in open(usable_path)]
    if ids_file:
        keep = {line.strip() for line in open(ids_file) if line.strip()}
        usable = [u for u in usable if u["article_id"] in keep]
    done = {json.loads(line)["article_id"] for line in open(out_path)} if os.path.exists(out_path) else set()
    usable = [u for u in usable if u["article_id"] not in done]
    db = psycopg.connect(load_config_from_env().database.url)
    bodies = dict(db.execute("SELECT article_id, body FROM article_content WHERE article_id = ANY(%s)",
                             [[u["article_id"] for u in usable]]).fetchall())
    sem = asyncio.Semaphore(CONC)
    with open(out_path, "a") as f:
        for coro in asyncio.as_completed([judge(sem, u, bodies.get(u["article_id"], "")) for u in usable]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
    print("done", len(usable), flush=True)


asyncio.run(main())
