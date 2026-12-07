"""Measure the prefilter: how often it recovers each op-ed's anchor story (a recall proxy)."""
import json
import statistics
import sys

base = sys.argv[1] if len(sys.argv) > 1 else "output/research/insight_gap"
R = [json.loads(line) for line in open(f"{base}/candidates_v1.jsonl")]
U = {json.loads(line)["article_id"]: json.loads(line) for line in open(f"{base}/usable_v1.jsonl")}
n = len(R)
print("op-eds", n)
inw = [r for r in R if r["anchor_in_window"]]
print("anchor in time window:", len(inw), "of", n)
ranks = [r["anchor_rank"] for r in inw]
for k in (1, 5, 10, 20, 40):
    print(f"anchor within top {k}: {sum(1 for x in ranks if x <= k) / len(inw):.1%}")
print("anchor in kept candidates:", sum(1 for r in R if r["anchor_in_candidates"]))
print("median anchor rank", statistics.median(ranks),
      "| median window size", statistics.median(r["window_size"] for r in R),
      "| median chunks", statistics.median(r["n_chunks"] for r in R))
print("median best_sim at rank 1 / 10 / 40:",
      *[round(statistics.median(r["candidates"][i]["best_sim"] for r in R if len(r["candidates"]) > i), 3)
        for i in (0, 9, 39)])
print("\nanchor OUTSIDE window (sample):")
for r in [r for r in R if not r["anchor_in_window"]][:6]:
    u = U[r["article_id"]]
    print("  ", r["published_at"][:10], u["title"][:55], "| anchor:", (u["anchor_title"] or "")[:55])
print("\nanchor ranked worst (sample):")
for r in sorted(inw, key=lambda r: -r["anchor_rank"])[:6]:
    u = U[r["article_id"]]
    print(f"   rank {r['anchor_rank']}: {u['title'][:55]} | anchor: {(u['anchor_title'] or '')[:55]}")
print("\none example candidate list:")
r = next(r for r in R if r["anchor_in_candidates"] and r["anchor_rank"] > 1)
print("  OP-ED:", U[r["article_id"]]["title"], "| anchor rank", r["anchor_rank"])
for c in r["candidates"][:12]:
    tag = "  <- anchor" if c["story_id"] == r["anchor_story_id"] else ""
    print(f"   {c['best_sim']:.3f} hits={c['chunk_hits']:2d}  {c['title'][:80]}{tag}")
