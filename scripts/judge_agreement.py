"""How well does each judge model agree with the human review decisions?
    python judge_agreement.py <pairs.json> <decisions.jsonl> <judge.jsonl> [<judge.jsonl> ...]
decisions.jsonl = the review overrides (token, ref, event, decision). Only pairs a human decided keep/drop
count toward agreement; human 'unsure' pairs are listed separately. September's verifier (Gemma) is scored
the same way from the pairs file, as the baseline to beat (its yes/no/unsure read as keep/drop/unsure).
"""
import collections
import json
import sys

pairs_path, dec_path, *judge_paths = sys.argv[1:]
P = {p["id"]: p for p in json.load(open(pairs_path))["pairs"]}
human = {f"{d['token']}_{d['ref']}_{d['event']}": d["decision"] for d in map(json.loads, open(dec_path))}
judges = {"September verifier (gemma)": {i: {"yes": "keep", "no": "drop"}.get(p["models"]["verifier"], "unsure")
                                        for i, p in P.items()}}
for f in judge_paths:
    rows = [json.loads(line) for line in open(f) if line.strip()]
    judges[rows[0]["model"]] = {r["id"]: r["decision"] for r in rows}

firm = [i for i, d in human.items() if d in ("keep", "drop")]
print(f"human decisions: {len(human)} ({collections.Counter(human.values())}); firm keep/drop: {len(firm)}")
for name, J in judges.items():
    for grp in ("flagged", "agreed", "all"):
        ids = [i for i in firm if grp == "all" or P[i]["models"]["group"] == grp]
        got = [J.get(i, "missing") for i in ids]
        agree = sum(g == human[i] for g, i in zip(got, ids))
        unsure = sum(g == "unsure" for g in got)
        wrong = [(i, human[i], g) for g, i in zip(got, ids) if g not in (human[i], "unsure")]
        print(f"{name[:30]:30} {grp:8} agree {agree}/{len(ids)}   model unsure {unsure}   opposite {len(wrong)}"
              + (f"  {wrong}" if wrong and grp != "all" else ""))
    hu = [i for i, d in human.items() if d == "unsure"]
    print(f"{'':30} human-unsure pairs -> {collections.Counter(J.get(i, 'missing') for i in hu)}\n")
