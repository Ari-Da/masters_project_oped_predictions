"""Off-the-shelf reranker baseline (NO training): re-sort a first-stage method's top N events with
Qwen3-Reranker-0.6B, which scores "does this document meet the query?" as P(yes). The trained reranker
(phase 4) will be this same model plus LoRA, so this is the number it has to beat.
    python rerank.py <rankings.json> "<first-stage method>" <out_rankings.json> [N=200] [ADAPTER_DIR]
Query = op-ed title + thesis. Document = up to 6 headlines (to the op-ed date) + the event summary.
Runs on the GPU and exits (frees VRAM).
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import igdata

rank_path, first, out_path = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
ADAPTER = sys.argv[5] if len(sys.argv) > 5 else None
MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = ("Given an opinion writer's claim, judge whether this news event is one the writer drew on: "
            "evidence for the claim or the news that prompted the piece")
MAXLEN, BATCH = 512, 16
R = f"{igdata.ROOT}/research"

usable = {}
for f in ("usable_v1.jsonl", "usable_v3.jsonl"):
    with open(f"{R}/{f}") as fh:
        usable.update({r["article_id"]: r for r in map(json.loads, fh)})
ops = json.load(open(f"{R}/harness/ops_all.json"))
src = json.load(open(rank_path))

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER).eval()
YES, NO = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
PRE = tok.encode("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                 "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n",
                 add_special_tokens=False)
SUF = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)


def doc_text(e, end):
    s = igdata.summary(e)
    return "Headlines: " + " | ".join(igdata.titles(e, end, 6)) + (f"\nSummary: {s}" if s else "")


@torch.no_grad()
def score(query, docs):
    out = []
    for a in range(0, len(docs), BATCH):
        texts = [f"<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: {d}" for d in docs[a:a + BATCH]]
        enc = tok(texts, truncation=True, max_length=MAXLEN - len(PRE) - len(SUF), add_special_tokens=False)
        batch = tok.pad({"input_ids": [PRE + x + SUF for x in enc["input_ids"]]}, padding=True,
                        return_tensors="pt").to("cuda")
        logits = model(**batch).logits[:, -1, :]
        out += torch.stack([logits[:, NO], logits[:, YES]], 1).float().log_softmax(1)[:, 1].exp().tolist()
    return out


name = f"reranker{' + LoRA' if ADAPTER else ' (off-the-shelf)'} over {first}, top {N}"
res = {"window_days": src["window_days"], "top": N, "systems": [name], "rankings": {}}
t0 = time.time()
for n, (tk, by_sys) in enumerate(src["rankings"].items(), 1):
    u = usable[ops[tk]["article_id"]]
    cand = by_sys[first][:N]
    s = score(u["title"] + ". " + u["description"], [doc_text(e, ops[tk]["published"]) for e in cand])
    res["rankings"][tk] = {name: [e for _, e in sorted(zip(s, cand), key=lambda x: -x[0])]}
    if n % 10 == 0:
        print(f"{n}/{len(src['rankings'])} op-eds, {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(out_path, "w"))
print(f"done -> {out_path}", flush=True)
