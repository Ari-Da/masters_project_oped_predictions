"""Step 3: route-B phrase search + merge with route-A prefilter candidates -> judge inputs.
Research scratch, read-only against the DB. Run on the server as the perspectives user:

  python phrase_search.py <recon_dir> <candidates_v1.jsonl> <usable_v1.jsonl>

For every batch with an extract_out: each non-historical event phrase (and the peg phrase) is
embedded exactly like the columnist's search_stories query (no prompt) and matched against stories
whose coverage touches [published - 365d, published]; top PER_PHRASE per phrase. Union with the
route-A list, cap at CAP (each phrase's top PROTECT are kept; the rest compete on best similarity).

Writes judge_in_NNN.json (what the judge sees: C-labels in date order, title, date, summary — no
route, no scores) and meta_NNN.json (C-label -> story id, routes, scores, nominating events).
"""
import glob
import json
import sys
import time
from datetime import datetime, timedelta

import numpy as np

from perspectives.common.config import load_config_from_env
from perspectives.common.db import Database
from perspectives.common.embedding import Embedder
from perspectives.common.gpu import gpu_section

WINDOW_DAYS_B = 365     # = the extractor's "historical" cutoff; the pilot's 90d lost 9 of 44 events
PER_PHRASE = 10         # pilot: 5 missed in-window stories (e.g. the Burbank ballot removal)
CAP = 100
PROTECT = 3             # each phrase's top-3 always survive the cap

recon, cand_path, usable_path = sys.argv[1:4]
cfg = load_config_from_env()
db = Database(cfg.database.url)
route_a = {}
for line in open(cand_path):
    r = json.loads(line)
    route_a[r["article_id"]] = r["candidates"]
pub = {}
for line in open(usable_path):
    u = json.loads(line)
    pub[u["article_id"]] = datetime.fromisoformat(u["published_at"])

batches = []
for fout in sorted(glob.glob(f"{recon}/extract_out_*.json")):
    n = fout[-8:-5]
    keys = json.load(open(f"{recon}/keys_{n}.json"))
    batches.append((n, keys, json.load(open(f"{recon}/extract_in_{n}.json")), json.load(open(fout))))
if not batches:
    sys.exit("no extract_out files")

earliest = min(pub[a] for _, keys, _, _ in batches for a in keys.values()) - timedelta(days=WINDOW_DAYS_B)
t = time.time()
st = db.query(
    "SELECT s.id, s.time_start, s.time_end, se.short_summary_embedding AS e "
    "FROM stories s JOIN story_enrichments se ON se.story_id = s.id AND se.is_current "
    "WHERE s.state IN ('COMPLETE','STALE') AND s.deprecated_by IS NULL "
    "AND se.short_summary_embedding IS NOT NULL AND s.time_end >= %s", [earliest])
sid = np.array([r["id"] for r in st])
t0 = np.array([r["time_start"].timestamp() for r in st])
t1 = np.array([r["time_end"].timestamp() for r in st])
E = np.stack([np.asarray(r["e"], dtype=np.float32) for r in st])
E /= np.linalg.norm(E, axis=1, keepdims=True)
print(f"loaded {len(sid)} stories in {time.time() - t:.1f}s", flush=True)

# every phrase to embed: (batch, op key, event id or 'PEG', text)
phrases = []
for n, keys, _, out in batches:
    for o in out:
        for e in o["events"]:
            if not e.get("historical"):
                phrases.append((n, o["key"], e["id"], e["phrase"]))
        if o.get("peg"):
            phrases.append((n, o["key"], "PEG", o["peg"]))
emb = Embedder(cfg.formation.embedding.model)
with gpu_section(cfg.database.url):
    Q = emb.encode([p[3] for p in phrases], batch_size=32).astype(np.float32)
emb.close()
print(f"encoded {len(phrases)} phrases", flush=True)

route_b = {}   # (batch, key) -> {story_id: {"sim": best, "events": [...]}}
for (n, key, eid, _), q in zip(phrases, Q):
    aid = dict(batches[[b[0] for b in batches].index(n)][1])[key]
    p = pub[aid].timestamp()
    win = np.nonzero((t0 <= p) & (t1 >= p - WINDOW_DAYS_B * 86400))[0]
    s = E[win] @ q
    for rank, j in enumerate(np.argsort(-s)[:PER_PHRASE]):
        rec = route_b.setdefault((n, key), {}).setdefault(str(sid[win[j]]),
                                                          {"sim": 0.0, "events": [], "best_rank": PER_PHRASE})
        rec["sim"] = max(rec["sim"], round(float(s[j]), 4))
        rec["best_rank"] = min(rec["best_rank"], rank)
        rec["events"].append(eid)

for n, keys, inp, out in batches:
    judge, meta = [], {}
    for i, o in zip(inp, out):
        aid = keys[i["key"]]
        a = {c["story_id"]: c for c in route_a.get(aid, [])}
        b = route_b.get((n, i["key"]), {})
        ids = set(a) | set(b)
        if len(ids) > CAP:
            # every phrase keeps its top PROTECT stories; the rest compete on their best similarity
            protected = {s for s in b if b[s]["best_rank"] < PROTECT}
            rest = sorted(ids - protected, reverse=True,
                          key=lambda s: max(a[s]["best_sim"] if s in a else 0, b[s]["sim"] if s in b else 0))
            ids = protected | set(rest[:max(CAP - len(protected), 0)])
        rows = {r["id"]: r for r in db.query(
            "SELECT s.id, s.time_start, se.title, se.short_summary FROM stories s "
            "JOIN story_enrichments se ON se.story_id = s.id AND se.is_current WHERE s.id = ANY(%s)",
            [list(ids)])}
        ordered = sorted(ids, key=lambda s: (rows[s]["time_start"], s))
        cands, m = [], {}
        for k, s in enumerate(ordered, 1):
            lab = f"C{k:02d}"
            cands.append({"c": lab, "date": rows[s]["time_start"].date().isoformat(),
                          "title": rows[s]["title"], "summary": rows[s]["short_summary"]})
            m[lab] = {"story_id": s, "route_a": s in a, "route_b": s in b,
                      "a_best_sim": a[s]["best_sim"] if s in a else None,
                      "a_chunk_hits": a[s]["chunk_hits"] if s in a else 0,
                      "b_sim": b[s]["sim"] if s in b else None,
                      "b_events": sorted(set(b[s]["events"])) if s in b else []}
        judge.append({"key": i["key"], "outlet": i["outlet"], "title": i["title"], "published": i["published"],
                      "paragraphs": i["paragraphs"], "peg_phrase": o.get("peg"),
                      "events": [{k2: e[k2] for k2 in ("id", "para", "phrase", "sentence", "historical")}
                                 for e in o["events"]],
                      "candidates": cands})
        meta[i["key"]] = {"article_id": aid, "candidates": m}
    json.dump(judge, open(f"{recon}/judge_in_{n}.json", "w"), ensure_ascii=False, indent=1)
    json.dump(meta, open(f"{recon}/meta_{n}.json", "w"))
    print(f"batch {n}: " + ", ".join(f"{j['key']}={len(j['candidates'])}" for j in judge), flush=True)
