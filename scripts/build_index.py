"""Build the research-only event indexes for the citation harness. Read-only against the DB.
Run on the server as the perspectives user:  python build_index.py <outdir> [since=2025-06-01]

  <outdir>/events_fts.sqlite  keyword index: one row per attached article title (+ one per current
                              event summary), carrying event_id / day / domain; table `enriched`
  <outdir>/vec_*.npy          vector index: centroids (float16) of events with >= 2 articles,
                              plus ids, seed day, and article counts, sorted by seed_time
"""
import os
import sqlite3
import sys
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from perspectives.common.config import load_config_from_env

out = sys.argv[1]
since = sys.argv[2] if len(sys.argv) > 2 else "2025-06-01"
os.makedirs(out, exist_ok=True)
url = load_config_from_env().database.url


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---- keyword index -------------------------------------------------------------------
db_path = f"{out}/events_fts.sqlite"
if os.path.exists(db_path):
    os.remove(db_path)
lite = sqlite3.connect(db_path)
lite.execute("PRAGMA journal_mode=OFF")
lite.execute("PRAGMA synchronous=OFF")
lite.execute("CREATE VIRTUAL TABLE docs USING fts5(text, event_id UNINDEXED, day UNINDEXED, "
             "domain UNINDEXED, kind UNINDEXED, tokenize='porter unicode61')")
lite.execute("CREATE TABLE enriched (event_id TEXT PRIMARY KEY)")

with psycopg.connect(url) as conn:
    t, n = time.time(), 0
    with conn.cursor(name="titles") as cur:
        cur.itersize = 50000
        cur.execute("SELECT title, event_id, published_at::date::text, source_root_domain FROM articles "
                    "WHERE event_id IS NOT NULL AND published_at >= %s", [since])
        while rows := cur.fetchmany(50000):
            lite.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, 'title')", rows)
            n += len(rows)
            if n % 1_000_000 < 50000:
                log(f"titles {n:,}")
    log(f"titles done {n:,} in {time.time() - t:.0f}s")
    with conn.cursor(name="summaries") as cur:
        cur.itersize = 20000
        cur.execute("SELECT ee.summary, ee.event_id, e.seed_time::date::text FROM event_enrichments ee "
                    "JOIN events e ON e.id = ee.event_id WHERE ee.is_current AND ee.summary IS NOT NULL "
                    "AND e.seed_time >= %s", [since])
        m = 0
        while rows := cur.fetchmany(20000):
            lite.executemany("INSERT INTO docs VALUES (?, ?, ?, '', 'summary')", rows)
            lite.executemany("INSERT OR IGNORE INTO enriched VALUES (?)", [(r[1],) for r in rows])
            m += len(rows)
    log(f"summaries done {m:,}")
lite.commit()
lite.execute("INSERT INTO docs(docs) VALUES('optimize')")
lite.commit()
lite.close()
log("fts built")

# ---- vector index --------------------------------------------------------------------
with psycopg.connect(url) as conn:
    register_vector(conn)
    total = conn.execute("SELECT count(*) FROM events WHERE seed_time >= %s AND centroid IS NOT NULL "
                         "AND article_count >= 2", [since]).fetchone()[0]
    log(f"vectors to load {total:,}")
    V = np.zeros((total, 1024), dtype=np.float16)
    ids, days, counts = [], [], []
    i = 0
    with conn.cursor(name="vecs", binary=True) as cur:
        cur.itersize = 20000
        cur.execute("SELECT id, seed_time::date::text, article_count, centroid FROM events "
                    "WHERE seed_time >= %s AND centroid IS NOT NULL AND article_count >= 2 "
                    "ORDER BY seed_time", [since])
        while rows := cur.fetchmany(20000):
            for eid, day, cnt, vec in rows:
                if i >= total:
                    break
                v = np.asarray(vec, dtype=np.float32)
                V[i] = v / (np.linalg.norm(v) or 1.0)
                ids.append(eid)
                days.append(day)
                counts.append(cnt)
                i += 1
            if i % 200000 < 20000:
                log(f"vectors {i:,}")
V = V[:i]
np.save(f"{out}/vec_matrix.npy", V)
np.save(f"{out}/vec_ids.npy", np.array(ids))
np.save(f"{out}/vec_days.npy", np.array(days, dtype="datetime64[D]"))
np.save(f"{out}/vec_counts.npy", np.array(counts, dtype=np.int32))
log(f"vectors done {i:,}")
