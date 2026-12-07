"""Build the two browsable SQLite files the Datasette viewer serves (read-only inputs, new outputs):

  viewer/research.sqlite  the op-ed corpus, its triage, and every gold set with readable events
  viewer/vectors.sqlite   a real vector database (sqlite-vec) over September 2026 news events

Run from research/scripts with the viewer venv (it has sqlite-vec):
    ~/insight_gap/viewer/.venv/bin/python build_viewer_db.py ~/insight_gap/viewer
"""
import glob
import json
import os
import sqlite3
import sys

import numpy as np
import sqlite_vec

import igdata

out = os.path.expanduser(sys.argv[1])
os.makedirs(out, exist_ok=True)
R = f"{igdata.ROOT}/research"
TEST_CUTOFF = "2026-09-10T17:54:20"


def fresh(path):
    if os.path.exists(path):
        os.remove(path)
    c = sqlite3.connect(path)
    c.execute("PRAGMA journal_mode=OFF")
    return c


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- research.sqlite -----------------------------------------------------------------
c = fresh(f"{out}/research.sqlite")
usable = {r["article_id"] for r in jsonl(f"{R}/usable_v3.jsonl")}
c.execute("""CREATE TABLE opeds (article_id TEXT PRIMARY KEY, title TEXT, outlet TEXT, author TEXT,
  published_at TEXT, split TEXT, topic TEXT, word_count INTEGER, category TEXT, thesis TEXT,
  in_final_corpus INTEGER, included_by_triage INTEGER, exclude_reason TEXT, own_event_id TEXT, url TEXT)""")
for r in jsonl(f"{R}/triaged_v1.jsonl"):
    c.execute("INSERT INTO opeds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        r["article_id"], r["title"], r["outlet"], r.get("author"), r["published_at"],
        "test" if r["published_at"] >= TEST_CUTOFF else "train", r.get("primary_topic"), r.get("word_count"),
        r.get("category"), r.get("description"), int(r["article_id"] in usable), int(bool(r.get("include"))),
        r.get("exclude_reason"), igdata.oped_event(r["article_id"]), r["url"]])
c.execute("CREATE TABLE oped_bodies (article_id TEXT PRIMARY KEY REFERENCES opeds(article_id), body TEXT)")
c.executemany("INSERT INTO oped_bodies VALUES (?, ?)",
              [(r["article_id"], r["body"]) for r in jsonl(f"{R}/bodies_v1.jsonl")])

c.execute("""CREATE TABLE gold_refs (gold_set TEXT, token TEXT, article_id TEXT REFERENCES opeds(article_id),
  published TEXT, ref TEXT, para TEXT, sentence TEXT, what_it_cites TEXT, confidence TEXT, n_events INTEGER,
  PRIMARY KEY (gold_set, token, ref))""")
c.execute("""CREATE TABLE gold_events (gold_set TEXT, token TEXT, article_id TEXT, ref TEXT, event_id TEXT,
  event_began TEXT, article_count INTEGER, in_story INTEGER, headline TEXT, summary TEXT,
  PRIMARY KEY (gold_set, token, ref, event_id))""")
for gp in sorted(glob.glob(f"{R}/harness/*/gold.jsonl")):
    gset = os.path.basename(os.path.dirname(gp))
    for g in jsonl(gp):
        for cit in g["citations"]:
            c.execute("INSERT OR IGNORE INTO gold_refs VALUES (?,?,?,?,?,?,?,?,?,?)", [
                gset, g["token"], g["article_id"], g["published"], cit["ref"], cit.get("para"),
                cit.get("sentence"), cit.get("description"), cit.get("confidence"), len(cit["events"])])
            meta = igdata.events(cit["events"])
            for e in cit["events"]:
                day, n, story = meta.get(e, (None, None, None))
                c.execute("INSERT OR IGNORE INTO gold_events VALUES (?,?,?,?,?,?,?,?,?,?)", [
                    gset, g["token"], g["article_id"], cit["ref"], e, day, n, story,
                    (igdata.titles(e, g["published"], 1) or [None])[0], igdata.summary(e)])
for t, col in (("gold_refs", "article_id"), ("gold_events", "event_id"), ("gold_events", "token")):
    c.execute(f"CREATE INDEX {t}_{col} ON {t}({col})")
c.commit()
print("research.sqlite:", {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                           for t in ("opeds", "oped_bodies", "gold_refs", "gold_events")}, flush=True)
c.close()

# ---- vectors.sqlite ------------------------------------------------------------------
V = np.load(f"{igdata.IDX}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{igdata.IDX}/vec_ids.npy")
vday = np.load(f"{igdata.IDX}/vec_days.npy")
vcnt = np.load(f"{igdata.IDX}/vec_counts.npy")
lo = int(np.searchsorted(vday, np.datetime64("2026-09-01")))
hi = int(np.searchsorted(vday, np.datetime64("2026-09-27"), side="right"))
pick = [i for i in range(lo, hi) if vcnt[i] >= 5]

c = fresh(f"{out}/vectors.sqlite")
c.enable_load_extension(True)
sqlite_vec.load(c)
c.enable_load_extension(False)
c.execute("""CREATE TABLE events (id INTEGER PRIMARY KEY, event_id TEXT UNIQUE, began TEXT,
  article_count INTEGER, headline TEXT, summary TEXT)""")
c.execute("CREATE VIRTUAL TABLE event_vectors USING vec0(id INTEGER PRIMARY KEY, "
          "embedding float[1024] distance_metric=cosine)")
for k, i in enumerate(pick, 1):
    e, day = str(vid[i]), str(vday[i])[:10]
    c.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
              [k, e, day, int(vcnt[i]), (igdata.titles(e, "2026-09-27", 1) or [None])[0], igdata.summary(e)])
    c.execute("INSERT INTO event_vectors (id, embedding) VALUES (?, ?)",
              [k, np.asarray(V[i], dtype=np.float32).tobytes()])
c.commit()
print(f"vectors.sqlite: {len(pick):,} events (2026-09-01..27, >= 5 articles), 1024 dims", flush=True)
c.close()
