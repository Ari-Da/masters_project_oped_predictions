"""Compare a second agent's citation outputs with Sonnet's on the same op-eds.
    python compare_agents.py <sonnet_harness_dir> <other_out_dir> [TOKEN,...]
Per op-ed: references, found; Sonnet's GOLD events (gold.jsonl there: matched + verified + hand-checked)
recovered by the other agent; the other agent's exact/probable events that Sonnet never matched ("extra").
Events count only from exact/probable matches, as in gold assembly.
"""
import glob
import json
import os
import sys

sdir, odir = sys.argv[1], sys.argv[2]
toks = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(os.path.basename(f)[4:-5] for f in glob.glob(f"{odir}/out_*.json"))
gold = {g["token"]: {e for c in g["citations"] for e in c["events"]} for g in map(json.loads, open(f"{sdir}/gold.jsonl"))}


def events(out):
    return {e for r in out["references"] if r["status"] == "found" and r.get("confidence") in ("exact", "probable")
            for e in r.get("events", [])}


def calls(tok):
    f = f"{odir}/trace_{tok}.jsonl"
    return sum(1 for _ in open(f)) if os.path.exists(f) else 0


T = {"g": 0, "hit": 0, "extra": 0, "sref": 0, "oref": 0, "sfound": 0, "ofound": 0}
print(f"{'op-ed':6} {'refs S/K':>9} {'found S/K':>10} {'Sonnet gold':>12} {'K found of it':>14} {'K extra':>8} {'K calls':>8}")
for t in toks:
    if not os.path.exists(f"{odir}/out_{t}.json"):
        print(f"{t:6} (not done)")
        continue
    s, o = json.load(open(f"{sdir}/out_{t}.json")), json.load(open(f"{odir}/out_{t}.json"))
    g, oe, se = gold.get(t, set()), events(o), events(s)
    hit, extra = len(g & oe), len(oe - se - g)
    sf = sum(r["status"] == "found" for r in s["references"])
    of = sum(r["status"] == "found" for r in o["references"])
    print(f"{t:6} {len(s['references']):>4}/{len(o['references']):<4} {sf:>5}/{of:<4} {len(g):>12} {hit:>14} {extra:>8} {calls(t):>8}")
    for k, v in (("g", len(g)), ("hit", hit), ("extra", extra), ("sref", len(s["references"])),
                 ("oref", len(o["references"])), ("sfound", sf), ("ofound", of)):
        T[k] += v
print(f"{'TOTAL':6} {T['sref']:>4}/{T['oref']:<4} {T['sfound']:>5}/{T['ofound']:<4} {T['g']:>12} {T['hit']:>14} {T['extra']:>8}")
if T["g"]:
    print(f"\nKimi recovered {T['hit']} of Sonnet's {T['g']} gold events ({T['hit'] / T['g']:.0%}); "
          f"{T['extra']} events Kimi matched that Sonnet never did (to be checked: real finds or errors).")
