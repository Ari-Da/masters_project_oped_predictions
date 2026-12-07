"""Qwen3-Reranker-0.6B for the sentence-level task: ONE definition of the prompt, the event document and the
yes/no score, shared by the off-the-shelf run, training and the trained run, so they cannot drift apart.

Score = logit("yes") - logit("no") at the last position (the model's P(yes) is its sigmoid); ranking by
either is identical. Document = up to 6 headlines (to the op-ed date) + the event summary.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import igdata

MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a sentence from an opinion piece, judge whether this news event is the one the sentence refers to"
MAXLEN = 512
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
YES, NO = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
PRE = tok.encode("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                 "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n",
                 add_special_tokens=False)
SUF = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
_docs = {}


def doc_text(e, end):
    if (e, end) not in _docs:
        s = igdata.summary(e)
        _docs[(e, end)] = "Headlines: " + " | ".join(igdata.titles(e, end, 6)) + (f"\nSummary: {s}" if s else "")
    return _docs[(e, end)]


def load(adapter=None, train=False, dtype=torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    return model.train() if train else model.eval()


def batch(query, docs):
    texts = [f"<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: {d}" for d in docs]
    enc = tok(texts, truncation=True, max_length=MAXLEN - len(PRE) - len(SUF), add_special_tokens=False)
    return tok.pad({"input_ids": [PRE + x + SUF for x in enc["input_ids"]]}, padding=True,
                   return_tensors="pt").to("cuda")


def logits(model, query, docs):
    """yes-minus-no logit per document (differentiable)."""
    out = model(**batch(query, docs), logits_to_keep=1).logits[:, -1, :]
    return (out[:, YES] - out[:, NO]).float()


@torch.no_grad()
def score(model, query, docs, bs=16):
    s = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(docs), bs):
            s += logits(model, query, docs[a:a + bs]).tolist()
    return s

