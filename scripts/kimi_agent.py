"""The citation-finding research agent, run by a model on Ollama Cloud instead of Claude Sonnet.
Same task text as harness/HARNESS_PROMPT.md and the same three tools (the running tool_server.py on :8792),
called as function tools instead of through Bash. Prints every tool call as it happens (for watching).

    python kimi_agent.py <harness_dir> <out_dir> <TOKEN>[,TOKEN...] [model=kimi-k3.1-pro] [concurrency<=2]

Reads <harness_dir>/op_<TOKEN>.json; writes <out_dir>/out_<TOKEN>.json in the harness output format (skips
tokens already done) and <out_dir>/trace_<TOKEN>.jsonl (one line per tool call: tool, query, ids returned).
"""
import asyncio
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from typing import Literal, Optional

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits

from perspectives.common.agent_model import build_model
from perspectives.common.config import AgentModelConfig, ProviderConfig

hdir, out_dir, toks = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
MODEL = sys.argv[4] if len(sys.argv) > 4 else "kimi-k3.1-pro"
CONC = min(int(sys.argv[5]) if len(sys.argv) > 5 else 2, 2)    # the Ollama key is shared with production
TOOLS_URL = "http://127.0.0.1:8792"
os.makedirs(out_dir, exist_ok=True)


class Ref(BaseModel):
    id: str = Field(description="R1, R2, ...")
    para: str = Field(description="paragraph id, e.g. P3")
    sentence: str = Field(description="the op-ed's exact words, at most 30, copied verbatim")
    description: str = Field(description="6-15 word factual description of the happening")
    status: Literal["found", "not_found", "historical"]
    events: list[str] = Field(default_factory=list, description="confirmed event ids, best first; [] unless found")
    confidence: Optional[Literal["exact", "probable", "unsure"]] = None


class Result(BaseModel):
    peg: Optional[str] = Field(description="id of the reference that prompted the piece, or null")
    references: list[Ref]


TASK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness", "HARNESS_PROMPT.md")).read().replace("{IN}", "the op-ed in the user message")
# Same task; only the tool section and the output step change (function tools instead of Bash, return
# instead of writing a file).
TASK = TASK.split("TOOLS.")[0] + """TOOLS. Three function tools:
- kw(query, days): matches words in article headlines (all events). Best for names, places, organisations, numbers.
- vec(query, days): matches meaning against event headlines (events with two or more articles). Best when the op-ed describes a happening without distinctive names. Phrase the query the way a headline would state the event.
- open_event(event_id): shows an event's headlines, outlets and dates, and its summary when it has one. Use it to confirm before you record a match.
- days limits how far back to look (default and maximum 365, counted back from the op-ed's date). The tools never return anything published after the op-ed.
- Each search lists up to 15 events: id | first day | article count | enriched flag | sample headlines.

TASK.""" + TASK.split("TASK.", 1)[1].split("OUTPUT:")[0] + """OUTPUT: return the result (peg + references) when every reference is resolved.
Each reference: id (R1, R2, ...), para, sentence (the op-ed's exact words, at most 30, copied verbatim),
description (6-15 word factual description of the happening), status found | not_found | historical,
events ([] unless found), confidence (exact | probable | unsure, or null unless found)."""

agent = Agent(build_model(AgentModelConfig(provider="ollama", ollama=ProviderConfig(model=MODEL, max_tokens=16384))),
              deps_type=dict, output_type=Result, instructions=TASK, retries=3)


def call(ctx, mode, **p):
    tok = ctx.deps["token"]
    url = f"{TOOLS_URL}/{mode}?" + urllib.parse.urlencode({"op": tok, **p})
    try:
        text = urllib.request.urlopen(url, timeout=120).read().decode()
    except Exception as e:
        text = f"tool error: {str(e)[:150]}"
    ids = [ln.split(" | ")[0].replace("EVENT ", "").strip() for ln in text.splitlines() if " | " in ln]
    q = p.get("q") or p.get("event", "")
    print(f"[{tok}] {mode:4} {q[:70]!r:74} -> {len(ids)} event{'s' if len(ids) != 1 else ''}", flush=True)
    with open(ctx.deps["trace"], "a") as fh:
        fh.write(json.dumps({"t": time.time(), "tool": mode, **p, "returned": ids}) + "\n")
    return text


@agent.tool
def kw(ctx: RunContext[dict], query: str, days: int = 365) -> str:
    """Keyword search over article headlines. Best for names, places, organisations, numbers."""
    return call(ctx, "kw", q=query, days=days)


@agent.tool
def vec(ctx: RunContext[dict], query: str, days: int = 365) -> str:
    """Meaning search over event headlines; phrase the query like a news headline."""
    return call(ctx, "vec", q=query, days=days)


@agent.tool
def open_event(ctx: RunContext[dict], event_id: str) -> str:
    """Show an event's headlines, outlets, dates and summary, to confirm a match."""
    return call(ctx, "open", event=event_id)


STOP = {"why": None}                                         # set on a quota 429: no further op-eds start


async def run_one(sem, tok):
    out = f"{out_dir}/out_{tok}.json"
    if os.path.exists(out):
        print(f"[{tok}] already done, skipping", flush=True)
        return
    op = json.load(open(f"{hdir}/op_{tok}.json"))
    prompt = "INPUT op-ed:\n" + json.dumps(op, ensure_ascii=False)
    async with sem:
        if STOP["why"]:
            return
        t0 = time.time()
        print(f"[{tok}] START  {op['outlet']} · {op['title'][:80]}", flush=True)
        try:
            res = await agent.run(prompt, deps={"token": tok, "trace": f"{out_dir}/trace_{tok}.jsonl"},
                                  usage_limits=UsageLimits(request_limit=150))
        except Exception as e:
            print(f"[{tok}] FAILED {str(e)[:200]}", flush=True)
            if "429" in str(e) and "usage limit" in str(e):
                STOP["why"] = "Ollama usage limit reached"
                print(f"STOPPING: {STOP['why']}; no further op-eds will start. Re-run later: finished ones are skipped.", flush=True)
            return
        r = res.output
        data = {"token": tok, "peg": r.peg, "model": MODEL, "references": [x.model_dump() for x in r.references]}
        json.dump(data, open(out, "w"), ensure_ascii=False, indent=1)
        st = [x.status for x in r.references]
        u = res.usage()
        print(f"[{tok}] DONE   {len(st)} refs: {st.count('found')} found, {st.count('not_found')} not found, "
              f"{st.count('historical')} historical · {u.requests} model requests · {time.time() - t0:.0f}s", flush=True)


async def main():
    sem = asyncio.Semaphore(CONC)
    await asyncio.gather(*(run_one(sem, t) for t in toks))
    print("STOPPED EARLY: " + STOP["why"] if STOP["why"] else "ALL DONE", flush=True)


asyncio.run(main())
