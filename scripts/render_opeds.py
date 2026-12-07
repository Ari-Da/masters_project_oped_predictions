"""Local viewer: a few op-eds with their cited sentences highlighted and the matched news events beside them.
Read-only DB. Run on the server:  python render_opeds.py <harness_dir> <ops.json> <usable,..> auto|TOK,TOK > page.html
"""
import html
import json
import os
import sys

import psycopg

from perspectives.common.config import load_config_from_env

hdir, ops_path, usable_paths, pick = sys.argv[1:5]
ops = json.load(open(ops_path))
db = psycopg.connect(load_config_from_env().database.url, autocommit=True)
usable = {}
for p in usable_paths.split(","):
    usable.update({json.loads(line)["article_id"]: json.loads(line) for line in open(p)})
gold = {r["token"]: r for r in (json.loads(line) for line in open(f"{hdir}/gold.jsonl"))}

if pick == "auto":            # a spread: mid-sized citation lists, one per outlet
    seen, toks = set(), []
    for t, g in sorted(gold.items(), key=lambda kv: abs(len(kv[1]["citations"]) - 7)):
        o = usable.get(g["article_id"], {}).get("outlet")
        if o and o not in seen:
            seen.add(o)
            toks.append(t)
        if len(toks) == 4:
            break
else:
    toks = pick.split(",")


def event_info(eid, end):
    d = db.execute("SELECT seed_time::date, article_count FROM events WHERE id = %s", [eid]).fetchone()
    heads = [r[0] for r in db.execute("SELECT DISTINCT title FROM articles WHERE event_id = %s AND "
                                      "published_at::date <= %s LIMIT 3", [eid, end]).fetchall()]
    return d, heads


e = html.escape
parts = []
for tok in toks:
    op = json.load(open(f"{hdir}/op_{tok}.json"))
    out = json.load(open(f"{hdir}/out_{tok}.json"))
    vpath = f"{hdir}/verify_{tok}.json"
    ver = {(v["ref"], v["event"]): v for v in json.load(open(vpath))} if os.path.exists(vpath) else {}
    g = {c["ref"]: set(c["events"]) for c in gold[tok]["citations"]}
    u = usable.get(ops[tok]["article_id"], {})
    by_para = {}
    for r in out["references"]:
        by_para.setdefault(r["para"], []).append(r)

    def cls(r):
        if r["id"] in g:
            return "gold"
        return {"historical": "hist", "not_found": "miss"}.get(r["status"], "flag")

    body = []
    for k, text in op["paragraphs"].items():
        t = e(text)
        for r in by_para.get(k, []):
            s = e(r["sentence"].strip())
            if s and s in t:
                t = t.replace(s, f'<mark class="{cls(r)}">{s}<sup>{r["id"]}</sup></mark>', 1)
            else:
                t += f' <sup class="{cls(r)}">{r["id"]}</sup>'
        body.append(f"<p>{t}</p>")
    refs = []
    for r in out["references"]:
        c = cls(r)
        label = {"gold": "cited, in gold", "hist": "older than a year", "miss": "not in our archive",
                 "flag": "found, not in gold"}[c]
        evs = []
        for ev in r.get("events", []):
            d, heads = event_info(ev, op["published"])
            v = ver.get((r["id"], ev), {})
            tag = ("gold" if ev in g.get(r["id"], set()) else "no") if v else ""
            vtxt = f' · verifier: {e(v.get("verdict", ""))}' if v else ""
            evs.append(f'<div class="ev {tag}"><b>{d[0] if d else ""}</b> · {d[1] if d else "?"} articles{vtxt}'
                       f'<br>{"<br>".join(e(h) for h in heads)}</div>')
        refs.append(f'<div class="ref {c}"><div class="rh"><span class="id">{r["id"]}</span> {e(r["description"])}'
                    f'<span class="lab">{label}</span></div>{"".join(evs)}</div>')
    parts.append(f"""<section><header><div class="meta">{e(op["outlet"])} · {e(op["published"])} · {tok}</div>
<h2>{e(op["title"])}</h2><div class="thesis">Thesis: {e(u.get("description", ""))}</div></header>
<div class="cols"><div class="text">{"".join(body)}</div><aside>{"".join(refs)}</aside></div></section>""")

print(f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Op-ed Citations</title><style>
:root{{--bg:#faf9f6;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e2dc;--gold:#d8f0dc;--goldb:#2f8a46;
--flag:#fdeccc;--flagb:#b7791f;--miss:#ececea;--missb:#8a8a85;--hist:#e2ebf7;--histb:#3b66a8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--muted:#9a9993;--card:#1f1f1d;--line:#34332f;
--gold:#1f3a26;--flag:#3b2f17;--miss:#2b2b29;--hist:#1d2a3d}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,system-ui,sans-serif}}
.top{{max-width:1200px;margin:0 auto;padding:24px 16px 0}} .top h1{{margin:0 0 6px;font-size:22px}}
.legend span{{display:inline-block;margin:4px 10px 0 0;padding:2px 8px;border-radius:4px;font-size:13px}}
section{{max-width:1200px;margin:24px auto;padding:20px 16px;background:var(--card);border:1px solid var(--line);border-radius:10px}}
.meta{{color:var(--muted);font-size:13px}} h2{{margin:4px 0}} .thesis{{color:var(--muted);font-style:italic}}
.cols{{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:24px;margin-top:14px}}
@media (max-width:800px){{.cols{{grid-template-columns:1fr}}}}
.text p{{margin:0 0 12px}} mark{{padding:1px 2px;border-radius:3px;color:inherit}} sup{{font-size:10px;margin-left:2px;font-weight:700}}
.gold{{background:var(--gold)}} .flag{{background:var(--flag)}} .miss{{background:var(--miss)}} .hist{{background:var(--hist)}}
aside{{font-size:13.5px}} .ref{{border-left:4px solid var(--line);padding:6px 10px;margin-bottom:10px;border-radius:0 6px 6px 0}}
.ref.gold{{border-color:var(--goldb)}} .ref.flag{{border-color:var(--flagb)}} .ref.miss{{border-color:var(--missb)}} .ref.hist{{border-color:var(--histb)}}
.rh{{font-weight:600}} .id{{font-family:ui-monospace,monospace;margin-right:4px}} .lab{{float:right;font-weight:400;color:var(--muted);font-size:12px}}
.ev{{margin:6px 0 0;padding:6px 8px;background:var(--bg);border-radius:4px;font-size:12.5px;color:var(--muted)}}
.ev.no{{text-decoration:line-through}}
</style></head><body><div class="top"><h1>What real columnists cited</h1>
<div>Each op-ed with every news reference the agent found. Highlighted sentences are the references; the events on the right are what it matched in our archive.</div>
<div class="legend"><span class="gold">cited and in gold</span><span class="flag">found but not in gold (flagged)</span>
<span class="miss">recent, not in our archive</span><span class="hist">older than a year</span></div></div>
{"".join(parts)}</body></html>""")
