"""Compare harness outputs for the same op-eds across runs, plus token usage of lean runs.
Run from output/research/insight_gap:  python3 scripts/compare_runs.py <ref_dir> <ref_prefix> <cand_dir> <cand_prefix> [nums...]
e.g. python3 scripts/compare_runs.py run100 R lean7 L 015
"""
import glob
import json
import os
import sys

ref_dir, rp, cand_dir, cp = sys.argv[1:5]
nums = sys.argv[5:] or sorted(os.path.basename(f)[5:-5] for f in glob.glob(f"harness/{cand_dir}/out_{cp}*.json"))


def load(p):
    return json.load(open(p))["references"] if os.path.exists(p) else None


tot = {"ref_found": 0, "cand_found": 0, "shared_events": 0, "ref_events": 0, "cand_events": 0}
for n in nums:
    ref, cand = load(f"harness/{ref_dir}/out_{rp}{n}.json"), load(f"harness/{cand_dir}/out_{cp}{n}.json")
    if ref is None or cand is None:
        print(n, "missing output")
        continue
    re_ = {e for r in ref if r["status"] == "found" and r.get("confidence") in ("exact", "probable") for e in r["events"]}
    ce = {e for r in cand if r["status"] == "found" and r.get("confidence") in ("exact", "probable") for e in r["events"]}
    rf = sum(r["status"] == "found" for r in ref)
    cf = sum(r["status"] == "found" for r in cand)
    tot["ref_found"] += rf
    tot["cand_found"] += cf
    tot["shared_events"] += len(re_ & ce)
    tot["ref_events"] += len(re_)
    tot["cand_events"] += len(ce)
    u = f"harness/{cand_dir}/usage_{cp}{n}.json"
    usage = ""
    if os.path.exists(u):
        j = json.load(open(u))
        us = j.get("usage", {})
        usage = (f" | turns {j.get('num_turns')} in {us.get('input_tokens', 0)} cache_write "
                 f"{us.get('cache_creation_input_tokens', 0)} cache_read {us.get('cache_read_input_tokens', 0)} "
                 f"out {us.get('output_tokens', 0)} cost ${j.get('total_cost_usd', 0):.3f}")
    print(f"{n}: refs {len(ref)} vs {len(cand)} | found {rf} vs {cf} | events {len(re_)} vs {len(ce)}, "
          f"shared {len(re_ & ce)}{usage}")
    if len(nums) <= 2:
        for label, refs in (("ref", ref), ("cand", cand)):
            print(f"  -- {label}")
            for r in refs:
                print(f"    {r['id']} [{r['status']}] {r.get('confidence')} {r.get('events')} | {r['description']}")
print("TOTAL", tot)
