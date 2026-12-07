"""Hand-review dump: op-ed text + each reference + each matched event's headlines. Read-only DB. Run on server:
  python dump_review.py <harness_dir> <ops.json> > review_dump.txt
"""
import glob
import json
import os
import sys

import psycopg

from perspectives.common.config import load_config_from_env

hdir, ops_path = sys.argv[1:3]
ops = json.load(open(ops_path))
db = psycopg.connect(load_config_from_env().database.url, autocommit=True)
gold = {r["token"]: r for r in (json.loads(line) for line in open(f"{hdir}/gold.jsonl"))}


def heads(eid, end):
    rows = db.execute("SELECT DISTINCT left(title, 110) FROM articles WHERE event_id = %s AND published_at::date <= %s "
                      "LIMIT 3", [eid, end]).fetchall()
    d = db.execute("SELECT seed_time::date, article_count FROM events WHERE id = %s", [eid]).fetchone()
    return f"{d[0]} ({d[1]}) " + " || ".join(r[0] for r in rows) if d else eid


for f in sorted(glob.glob(f"{hdir}/out_*.json")):
    tok = os.path.basename(f)[4:-5]
    op = json.load(open(f"{hdir}/op_{tok}.json"))
    out = json.load(open(f))
    g = {c["ref"]: c["events"] for c in gold[tok]["citations"]}
    print(f"\n######## {tok} | {op['published']} | {op['outlet']} | {op['title']}")
    for k, p in op["paragraphs"].items():
        print(f"{k}: {p}")
    print(f"-- references (peg {out.get('peg')}); GOLD marked *")
    for r in out["references"]:
        mark = "*" if r["id"] in g else " "
        print(f"{mark}{r['id']} [{r['status']}/{r.get('confidence')}] {r['para']} {r['description']}")
        for e in r.get("events", []):
            print(f"      {'+' if e in g.get(r['id'], []) else '-'} {e} {heads(e, op['published'])}")
