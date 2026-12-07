"""Local stand-in for every Postgres read the insight-gap scripts used to make.

Reads only Ariana's frozen snapshot under $IG_ROOT (default ~/insight_gap), read-only, and never
opens a network database connection:
  idx/events_fts.sqlite   article titles (day, outlet) + current event summaries, built 2026-09-27
  idx/by_event.sqlite     event -> rows lookup into the above (scripts/build_event_lookup.py)
  meta.sqlite             events (seed day, article count, in-story) + op-ed -> event, exported 2026-11-20
  research/bodies_v1.jsonl  op-ed bodies, as fetched when the corpus was built

Known differences from the old live-DB reads:
  - titles come oldest-first (Postgres returned an arbitrary 3 of DISTINCT), so a listing may show
    different example titles for the same event; ids, counts and windows are unchanged;
  - summaries are those current on 2026-09-27, not today's;
  - only events seeded on/after 2025-06-01 exist (the index's own horizon).
"""
import json
import os
import sqlite3
import threading

ROOT = os.environ.get("IG_ROOT", os.path.expanduser("~/insight_gap"))
IDX = f"{ROOT}/idx"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"   # = config/base.yaml formation.embedding.model (built the centroids)

_local = threading.local()


def _db():
    if not hasattr(_local, "c"):
        c = sqlite3.connect(f"file:{IDX}/events_fts.sqlite?mode=ro", uri=True)
        c.execute(f"ATTACH 'file:{IDX}/by_event.sqlite?mode=ro' AS ev")
        c.execute(f"ATTACH 'file:{ROOT}/meta.sqlite?mode=ro' AS meta")
        _local.c = c
    return _local.c


def events(ids):
    """{event_id: (seed_day, article_count, in_story)} for the ids that exist."""
    ids, out = list(set(ids)), {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.update({r[0]: tuple(r[1:]) for r in _db().execute(
            f"SELECT id, seed_day, article_count, in_story FROM meta.events WHERE id IN ({','.join('?' * len(chunk))})",
            chunk)})
    return out


def event(eid):
    return events([eid]).get(eid)


def articles(eid, end, limit=40):
    """[(day, outlet, title)] of the event's articles published on/before `end`, oldest first."""
    return _db().execute(
        "SELECT x.day, d.domain, d.text FROM ev.ev_doc x JOIN docs d ON d.rowid = x.rid "
        "WHERE x.event_id = ? AND x.kind = 0 AND x.day <= ? ORDER BY x.day, x.rid LIMIT ?",
        [eid, str(end), limit]).fetchall()


def titles(eid, end, n):
    """The first n distinct titles of the event's articles published on/before `end`."""
    seen = []
    for _, _, t in articles(eid, end, limit=n * 20):
        if t not in seen:
            seen.append(t)
            if len(seen) == n:
                break
    return seen


def summary(eid):
    r = _db().execute("SELECT d.text FROM ev.ev_doc x JOIN docs d ON d.rowid = x.rid "
                      "WHERE x.event_id = ? AND x.kind = 1 LIMIT 1", [eid]).fetchone()
    return r[0] if r else None


def enriched(ids):
    """The subset of ids that had a current summary on 2026-09-27."""
    ids, out = list(set(ids)), set()
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out |= {r[0] for r in _db().execute(
            f"SELECT event_id FROM enriched WHERE event_id IN ({','.join('?' * len(chunk))})", chunk)}
    return out


def oped_event(article_id):
    """The event a corpus op-ed itself sits in (its own anchor), or None."""
    r = _db().execute("SELECT event_id FROM meta.oped_event WHERE article_id = ?", [article_id]).fetchone()
    return r[0] if r else None


def bodies(article_ids):
    """{article_id: body} from bodies_v1.jsonl."""
    want = set(article_ids)
    with open(f"{ROOT}/research/bodies_v1.jsonl") as f:
        return {r["article_id"]: r["body"] for r in map(json.loads, f) if r["article_id"] in want}
