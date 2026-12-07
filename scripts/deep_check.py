"""Pilot deep check: for every event the judge marked not_covered, search ALL stories (any state,
no date window) by the phrase and print the top hits, so a human/agent can tell a search miss
from an event the archive never covered. Read-only.

  python deep_check.py <recon_dir> <usable_v1.jsonl> > deep_check.txt
"""
import glob
import json
import sys

import numpy as np

from perspectives.common.config import load_config_from_env
from perspectives.common.db import Database
from perspectives.common.embedding import Embedder

recon, usable_path = sys.argv[1:3]
pub = {json.loads(line)["article_id"]: json.loads(line)["published_at"][:10] for line in open(usable_path)}
todo = []
for fj in sorted(glob.glob(f"{recon}/judge_out_*.json")):
    n = fj[-8:-5]
    ex = {o["key"]: o for o in json.load(open(f"{recon}/extract_out_{n}.json"))}
    ji = {o["key"]: o for o in json.load(open(f"{recon}/judge_in_{n}.json"))}
    keys = json.load(open(f"{recon}/keys_{n}.json"))
    for o in json.load(open(fj)):
        ev = {e["id"]: e for e in ex[o["key"]]["events"]}
        for e in o["events"]:
            if e["status"] == "not_covered":
                todo.append((ji[o["key"]]["title"], pub[keys[o["key"]]], ev[e["id"]]["phrase"]))

cfg = load_config_from_env()
db = Database(cfg.database.url)
emb = Embedder(cfg.formation.embedding.model, device="cpu")
Q = emb.encode([t[2] for t in todo])
for (title, date, phrase), q in zip(todo, Q):
    rows = db.query(
        "SELECT s.id, s.state, s.time_start::date AS d, se.title, "
        "1 - (se.short_summary_embedding <=> %s) AS sim "
        "FROM story_enrichments se JOIN stories s ON s.id = se.story_id "
        "WHERE se.is_current AND se.short_summary_embedding IS NOT NULL AND s.deprecated_by IS NULL "
        "ORDER BY se.short_summary_embedding <=> %s LIMIT 6", [q, q])
    print(f"\n## op-ed {date} | {title[:70]}\n   EVENT: {phrase}")
    for r in rows:
        print(f"   {r['sim']:.3f} {r['d']} {r['state']:9s} {r['title'][:95]}")
