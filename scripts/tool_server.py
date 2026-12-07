"""Citation-harness tool service (research only). Runs on thinkpattern in Ariana's account, bound to
localhost; agents reach it through tool.py over ssh. Reads only the frozen snapshot via igdata.py.

  python tool_server.py <idx_dir> <ops.json> <calls.jsonl> [port=8792]   (8791 is taken on thinkpattern)

Every request names an op-ed token (T01..). The service fixes the time window from that op-ed's
publish date, so nothing published after it can ever be returned (no leakage), and logs the call.

  /kw?op=T01&q=words&days=365     keyword search over event article titles + summaries
  /vec?op=T01&q=phrase&days=365   vector search over centroids of events with >= 2 articles
  /open?op=T01&event=ID           an event's articles (to the op-ed date) + summary if enriched
"""
import json
import re
import sqlite3
import sys
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

import igdata
from perspectives.common.embedding import Embedder

idx, ops_path, log_path = sys.argv[1:4]
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 8792
TOP, MAX_DAYS = 15, 365
CLUSTER_PROMPT = "Instruct: Cluster news headlines about the same real-world event\n"  # = formation's

ops = json.load(open(ops_path))                       # token -> {"article_id", "published"}
V = np.load(f"{idx}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{idx}/vec_ids.npy")
vday = np.load(f"{idx}/vec_days.npy")
emb = Embedder(igdata.EMBED_MODEL, device="cpu")
emb_lock, log_lock = threading.Lock(), threading.Lock()
local = threading.local()
print(f"loaded {len(vid):,} event vectors, {len(ops)} op-eds", flush=True)


def lite():
    if not hasattr(local, "lite"):
        local.lite = sqlite3.connect(f"file:{idx}/events_fts.sqlite?mode=ro", uri=True)
    return local.lite


def window(op, days):
    end = date.fromisoformat(ops[op]["published"])
    return end - timedelta(days=min(max(int(days), 1), MAX_DAYS)), end


def describe(ids, end):
    """Compact lines for a list of event ids: first day, article count, enriched, 3 titles."""
    if not ids:
        return []
    meta = igdata.events(ids)
    enriched = {r[0] for r in lite().execute(
        f"SELECT event_id FROM enriched WHERE event_id IN ({','.join('?' * len(ids))})", list(ids))}
    out = []
    for e in ids:
        if e in meta:
            d, n, _ = meta[e]
            out.append(f"{e} | {d} | {n} articles{' | enriched' if e in enriched else ''} | "
                       + " || ".join(igdata.titles(e, end, 3)))
    return out


def kw(op, q, days):
    start, end = window(op, days)
    terms = [t for t in re.findall(r"[\w$%.-]+", q) if len(t) > 1][:8]
    if not terms:
        return ["no usable terms"]
    match = " ".join('"' + t.replace('"', "") + '"' for t in terms)
    c = lite()
    deadline = time.time() + 15
    c.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        rows = c.execute("SELECT event_id, bm25(docs) FROM docs WHERE docs MATCH ? AND day >= ? AND day <= ? "
                         "ORDER BY bm25(docs) LIMIT 500", [match, start.isoformat(), end.isoformat()]).fetchall()
    except sqlite3.OperationalError:
        return ["query too broad or too slow: add more distinctive terms (names, places, numbers)"]
    finally:
        c.set_progress_handler(None, 0)
    best = {}
    for e, r in rows:
        best.setdefault(e, r)
    ids = sorted(best, key=best.get)[:TOP]
    return describe(ids, end) or ["no events matched"]


def vec(op, q, days):
    start, end = window(op, days)
    with emb_lock:
        qv = emb.encode(q, prompt=CLUSTER_PROMPT).astype(np.float32)
    lo = int(np.searchsorted(vday, np.datetime64(start)))
    hi = int(np.searchsorted(vday, np.datetime64(end), side="right"))
    best_s, best_i = np.empty(0, np.float32), np.empty(0, np.int64)
    for a in range(lo, hi, 200000):
        b = min(a + 200000, hi)
        s = np.asarray(V[a:b], dtype=np.float32) @ qv
        k = np.argpartition(-s, min(TOP, len(s) - 1))[:TOP] if len(s) > TOP else np.arange(len(s))
        best_s, best_i = np.concatenate([best_s, s[k]]), np.concatenate([best_i, k + a])
    order = np.argsort(-best_s)[:TOP]
    return describe([str(vid[i]) for i in best_i[order]], end) or ["no events in window"]


def open_event(op, event):
    _, end = window(op, MAX_DAYS)
    row = igdata.event(event)
    if not row:
        return ["unknown event id"]
    if date.fromisoformat(row[0]) > end:
        return ["this event began after the op-ed was published; it cannot be a citation"]
    arts = igdata.articles(event, end, 40)
    summ = igdata.summary(event)
    out = [f"EVENT {event} | began {row[0]} | {row[1]} articles | "
           + ("enriched" if summ else "not enriched (titles only)")]
    if summ:
        out.append(f"SUMMARY: {summ}")
    out += [f"  {d} {dom}: {t}" for d, dom, t in arts]
    return out


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        p = {k: v[0] for k, v in parse_qs(u.query).items()}
        op = p.get("op", "")
        try:
            if op not in ops:
                lines = [f"unknown op token {op!r}"]
            elif u.path == "/kw":
                lines = kw(op, p.get("q", ""), p.get("days", MAX_DAYS))
            elif u.path == "/vec":
                lines = vec(op, p.get("q", ""), p.get("days", MAX_DAYS))
            elif u.path == "/open":
                lines = open_event(op, p.get("event", ""))
            else:
                lines = ["unknown endpoint"]
        except Exception as e:
            lines = [f"tool error: {str(e)[:200]}"]
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)
        with log_lock, open(log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "op": op, "endpoint": u.path, **{k: v for k, v in p.items() if k != "op"},
                                "returned": [ln.split(" | ")[0].replace("EVENT ", "") for ln in lines if " | " in ln]}) + "\n")

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
