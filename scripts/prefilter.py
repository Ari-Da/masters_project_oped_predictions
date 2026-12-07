"""Insight-gap step 3: candidate prefilter. Research scratch, NOT pipeline code.

For each usable op-ed: clean + chunk the body, embed chunks with the pipeline's content
embedder (same model and no-prompt query encoding the columnist's search_stories uses),
and rank the stories whose coverage touches [published_at - 30d, published_at] against
their current short_summary_embedding. Writes one JSON line per op-ed with its ranked
candidates. Read-only against the DB.

Run on the server as the perspectives user:
  python prefilter.py <usable_v1.jsonl> <out.jsonl>
"""
import json
import re
import sys
import time
from datetime import datetime, timedelta

import numpy as np

from perspectives.common.config import load_config_from_env
from perspectives.common.db import Database
from perspectives.common.embedding import Embedder
from perspectives.common.gpu import gpu_section

WINDOW_DAYS = 30
PER_CHUNK_TOP = 10      # each chunk nominates its top-N stories
KEEP = 40               # candidates kept per op-ed, by best chunk similarity
MIN_CHUNK_WORDS, MAX_CHUNK_WORDS = 60, 180

_MD_IMG = re.compile(r"!?\[[^\]]*\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")


def chunks_of(title: str, body: str) -> list[str]:
    lines = [_URL.sub("", _MD_IMG.sub("", ln)).strip() for ln in body.split("\n")]
    lines = [ln for ln in lines if len(ln.split()) >= 8]          # drop captions, bylines, furniture
    out, cur = [title], []
    for ln in lines:
        cur.append(ln)
        if sum(len(x.split()) for x in cur) >= MIN_CHUNK_WORDS:
            out.append(" ".join(" ".join(cur).split()[:MAX_CHUNK_WORDS]))
            cur = []
    if cur and sum(len(x.split()) for x in cur) >= 25:
        out.append(" ".join(" ".join(cur).split()[:MAX_CHUNK_WORDS]))
    return out


def main(inp: str, outp: str) -> None:
    cfg = load_config_from_env()
    db = Database(cfg.database.url)
    ops = [json.loads(line) for line in open(inp)]
    ids = [o["article_id"] for o in ops]
    bodies = {r["article_id"]: r["body"] for r in db.query(
        "SELECT article_id, body FROM article_content WHERE article_id = ANY(%s)", [ids])}

    t = time.time()
    earliest = min(datetime.fromisoformat(o["published_at"]) for o in ops) - timedelta(days=WINDOW_DAYS)
    st = db.query(
        "SELECT s.id, s.time_start, s.time_end, se.title, se.short_summary_embedding AS e "
        "FROM stories s JOIN story_enrichments se ON se.story_id = s.id AND se.is_current "
        "WHERE s.state IN ('COMPLETE','STALE') AND s.deprecated_by IS NULL "
        "AND se.short_summary_embedding IS NOT NULL AND s.time_end >= %s", [earliest])
    sid = np.array([r["id"] for r in st])
    title = {r["id"]: r["title"] for r in st}
    t0 = np.array([r["time_start"].timestamp() for r in st])
    t1 = np.array([r["time_end"].timestamp() for r in st])
    E = np.stack([np.asarray(r["e"], dtype=np.float32) for r in st])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    idx = {s: i for i, s in enumerate(sid)}
    print(f"loaded {len(sid)} stories in {time.time() - t:.1f}s", flush=True)

    per_op = [chunks_of(o["title"], bodies.get(o["article_id"], "")) for o in ops]
    flat = [c for cs in per_op for c in cs]
    emb = Embedder(cfg.formation.embedding.model)
    t = time.time()
    with gpu_section(cfg.database.url):
        Q = emb.encode(flat, batch_size=32).astype(np.float32)
    emb.close()
    print(f"encoded {len(flat)} chunks in {time.time() - t:.1f}s", flush=True)

    k = 0
    with open(outp, "w") as f:
        for o, cs in zip(ops, per_op):
            q = Q[k:k + len(cs)]
            k += len(cs)
            pub = datetime.fromisoformat(o["published_at"]).timestamp()
            mask = (t0 <= pub) & (t1 >= pub - WINDOW_DAYS * 86400)
            win = np.nonzero(mask)[0]
            S = q @ E[win].T                                   # chunks x window stories
            best = S.max(axis=0)
            top = np.argsort(-S, axis=1)[:, :PER_CHUNK_TOP]    # per-chunk nominations
            hits = np.bincount(top.ravel(), minlength=len(win))
            nominated = np.unique(top.ravel())
            order = nominated[np.argsort(-best[nominated])][:KEEP]
            cands = [{"story_id": str(sid[win[j]]), "title": title[sid[win[j]]],
                      "best_sim": round(float(best[j]), 4), "chunk_hits": int(hits[j]),
                      "best_chunk": int(S[:, j].argmax())} for j in order]
            a = o["anchor_story_id"]
            rank_all = None
            if a in idx and mask[idx[a]]:
                aj = int(np.nonzero(win == idx[a])[0][0])
                rank_all = int((best > best[aj]).sum()) + 1
            f.write(json.dumps({
                "article_id": o["article_id"], "published_at": o["published_at"],
                "anchor_story_id": a, "anchor_in_window": rank_all is not None,
                "anchor_rank": rank_all,
                "anchor_in_candidates": any(c["story_id"] == a for c in cands),
                "n_chunks": len(cs), "window_size": int(len(win)), "candidates": cands}) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
