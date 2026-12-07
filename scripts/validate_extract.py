"""Validate extraction outputs against their inputs: keys, paragraph coverage, verbatim sentences.

  python validate_extract.py <recon_dir>      e.g. output/research/insight_gap/recon/pilot
Prints one line per problem and a summary. Exit code 1 if any batch is unusable.
"""
import glob
import json
import re
import sys

d = sys.argv[1]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[‘’“”\"']", "", s)).strip().lower()


bad, n_ops, n_ev, n_nonverbatim, n_uncovered, n_hist, n_nopeg = 0, 0, 0, 0, 0, 0, 0
for fin in sorted(glob.glob(f"{d}/extract_in_*.json")):
    fout = fin.replace("extract_in_", "extract_out_")
    try:
        out = json.load(open(fout))
    except Exception as e:
        print("MISSING/UNPARSEABLE", fout, str(e)[:80])
        bad += 1
        continue
    inp = json.load(open(fin))
    if [o.get("key") for o in out] != [i["key"] for i in inp]:
        print("KEY MISMATCH", fout, [o.get("key") for o in out])
        bad += 1
        continue
    for i, o in zip(inp, out):
        n_ops += 1
        seen = set(o.get("no_events", []))
        n_nopeg += o.get("peg") is None
        for e in o["events"]:
            n_ev += 1
            n_hist += bool(e.get("historical"))
            seen |= {e["para"], *e.get("also_in", [])}
            if norm(e["sentence"])[:60] not in norm(i["paragraphs"].get(e["para"], "")):
                n_nonverbatim += 1
                print(f"NON-VERBATIM {fout[-8:-5]} {i['key']} {e['id']} {e['para']}: {e['sentence'][:70]}")
        missing = set(i["paragraphs"]) - seen
        if missing:
            n_uncovered += len(missing)
            print(f"UNCOVERED {fout[-8:-5]} {i['key']}: {sorted(missing, key=lambda p: int(p[1:]))}")
print(f"op-eds {n_ops} events {n_ev} (historical {n_hist}) no-peg {n_nopeg} "
      f"non-verbatim {n_nonverbatim} uncovered paragraphs {n_uncovered} bad batches {bad}")
sys.exit(1 if bad else 0)
