"""Smoke test: replay recorded harness tool calls against the local tool server and compare the
event ids it returns with what the original (live-DB) server returned.
    python replay_calls.py <calls.jsonl> [n=150] [port=8792]
Sample: every call of op-ed X001, plus a seeded random sample of the rest.
"""
import json
import random
import sys
import time
import urllib.parse
import urllib.request

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8792
rows = [json.loads(line) for line in open(path)]
rows = [r for r in rows if r["endpoint"] in ("/kw", "/vec", "/open")]
x001 = [r for r in rows if r["op"] == "X001"]
rest = [r for r in rows if r["op"] != "X001"]
sample = x001 + random.Random(7).sample(rest, min(n, len(rest)))

stats = {}
diffs = []
for r in sample:
    params = {k: v for k, v in r.items() if k not in ("t", "endpoint", "returned")}
    url = f"http://127.0.0.1:{port}{r['endpoint']}?" + urllib.parse.urlencode(params)
    t = time.time()
    body = urllib.request.urlopen(url, timeout=120).read().decode()
    dt = time.time() - t
    got = [ln.split(" | ")[0].replace("EVENT ", "") for ln in body.splitlines() if " | " in ln]
    old = r["returned"]
    s = stats.setdefault(r["endpoint"], {"calls": 0, "same_list": 0, "same_set": 0, "overlap": 0.0, "secs": 0.0})
    s["calls"] += 1
    s["same_list"] += got == old
    s["same_set"] += set(got) == set(old)
    s["overlap"] += len(set(got) & set(old)) / max(len(set(old)), 1) if old else float(not got)
    s["secs"] += dt
    if set(got) != set(old):
        diffs.append((r["endpoint"], r["op"], params.get("q") or params.get("event"),
                      sorted(set(old) - set(got))[:5], sorted(set(got) - set(old))[:5], body.splitlines()[:1]))

for ep, s in stats.items():
    c = s["calls"]
    print(f"{ep:6} {c:4} calls | identical list {s['same_list']}/{c} | same ids {s['same_set']}/{c} | "
          f"mean overlap {s['overlap'] / c:.1%} | {s['secs'] / c:.2f}s per call")
print(f"\n{len(diffs)} calls with different ids (first 12):")
for d in diffs[:12]:
    print(" ", d)
