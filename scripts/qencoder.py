"""The sentence (query) side of the embedder, trainable, plus archive search on the GPU. The EVENT side is
never touched: events stay at their stored vectors (idx/vec_matrix.npy, built by the original
Qwen3-Embedding-0.6B), and a trained query encoder is only ever graded against those.

Encoding matches perspectives.common.embedding.Embedder: SentenceTransformer, max 512 tokens, the
citesearch.PROMPT prefix, unit-norm output. Without an adapter it reproduces the untrained embedder.
"""
from datetime import timedelta

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import citesearch as cs
import igdata


def load(adapter=None, train=False, lora=None):
    m = SentenceTransformer(igdata.EMBED_MODEL, device="cuda")
    m.max_seq_length = min(m.max_seq_length or 512, 512)
    if adapter:
        from peft import PeftModel
        m[0].model = PeftModel.from_pretrained(m[0].model, adapter, is_trainable=train)
    elif lora:
        from peft import get_peft_model
        m[0].model.gradient_checkpointing_enable()          # memory: the archive already holds ~3.9 GB of the GPU
        m[0].model.enable_input_require_grads()
        m[0].model = get_peft_model(m[0].model, lora)
    return m.train() if train else m.eval()


def encode(m, texts):
    """Differentiable unit-norm sentence vectors, (n, 1024) float32, on the GPU."""
    feats = m.tokenize([cs.PROMPT + t for t in texts])
    feats = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in feats.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(feats)["sentence_embedding"]
    return torch.nn.functional.normalize(out.float(), dim=-1)


_VG = None


def archive():
    """All event vectors on the GPU (fp16, ~3.9 GB)."""
    global _VG
    if _VG is None:
        _VG = torch.from_numpy(np.ascontiguousarray(cs.V)).to("cuda")
    return _VG


def window(end):
    lo = int(np.searchsorted(cs.vday, np.datetime64(end - timedelta(days=cs.WINDOW))))
    hi = int(np.searchsorted(cs.vday, np.datetime64(end), side="right"))
    return lo, hi


@torch.no_grad()
def top(qv, end, k=cs.TOP):
    """Top-k event ids for each row of qv (torch, (n, 1024)) within the op-ed's window."""
    lo, hi = window(end)
    s = archive()[lo:hi] @ qv.half().T                                                # (window, n)
    idx = torch.topk(s, min(k, hi - lo), dim=0).indices.T.cpu().numpy() + lo         # (n, k)
    return [[str(cs.vid[i]) for i in row] for row in idx]
