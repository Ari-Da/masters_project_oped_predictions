"""One-time: build idx/by_event.sqlite, an event_id -> row lookup over idx/events_fts.sqlite.

The FTS table can only be searched by words; finding "all titles of event X" in it is a scan of
20M rows. This side table lets igdata.py list an event's titles and summary instantly.
    python build_event_lookup.py ~/insight_gap/idx        (~1 GB, a few minutes; reads idx read-only)
Set TMPDIR / SQLITE_TMPDIR under your home folder first; the sort spills to disk.
"""
import os
import sqlite3
import sys
import time

idx = os.path.expanduser(sys.argv[1])
out, tmp = f"{idx}/by_event.sqlite", f"{idx}/by_event.sqlite.tmp"
if os.path.exists(tmp):
    os.remove(tmp)
t = time.time()
c = sqlite3.connect(f"file:{tmp}", uri=True)
c.execute("PRAGMA journal_mode=OFF")
c.execute("PRAGMA synchronous=OFF")
c.execute(f"ATTACH 'file:{idx}/events_fts.sqlite?mode=ro' AS src")
c.execute("CREATE TABLE raw (event_id TEXT, kind INTEGER, day TEXT, rid INTEGER)")
c.execute("INSERT INTO raw SELECT event_id, kind = 'summary', day, rowid FROM src.docs")
print(f"scanned {c.execute('SELECT count(*) FROM raw').fetchone()[0]:,} rows in {time.time() - t:.0f}s", flush=True)
c.execute("CREATE TABLE ev_doc (event_id TEXT, kind INTEGER, day TEXT, rid INTEGER, "
          "PRIMARY KEY (event_id, kind, day, rid)) WITHOUT ROWID")
c.execute("INSERT INTO ev_doc SELECT * FROM raw ORDER BY 1, 2, 3, 4")
c.execute("DROP TABLE raw")
c.commit()
c.execute("DETACH src")
c.execute("VACUUM")
c.close()
os.replace(tmp, out)
print(f"done in {time.time() - t:.0f}s -> {out} ({os.path.getsize(out) / 1e9:.2f} GB)", flush=True)
