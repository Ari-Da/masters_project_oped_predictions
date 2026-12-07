"""Rough topic spread of the usable corpus: keyword buckets over title + description.
First matching bucket wins, in the order listed. Crude by design; it is a sanity look, not a label."""
import collections
import json
import re
import sys

base = sys.argv[1]
BUCKETS = [
    ("Iran / Israel / Middle East", r"\biran|israel|gaza|hamas|hezbollah|lebanon|hormuz|tehran|netanyahu|middle east|saudi|syria|houthi|yemen|qatar|doha"),
    ("Russia / Ukraine", r"ukrain|russia|putin|kyiv|zelensk|kremlin|nato"),
    ("US elections / midterms", r"midterm|election|primary|senate race|campaign|ballot|voter|democrats?\b|republicans?\b|gop\b"),
    ("Trump administration / courts / law", r"trump|white house|supreme court|justice department|doj\b|ice\b|immigra|deport|executive order|congress|pardon"),
    ("Trade / tariffs", r"tariff|trade war|trade deal|export"),
    ("Economy / markets / Fed", r"\bfed\b|federal reserve|inflation|interest rate|bond|market|stock|economy|recession|jobs|treasury|debt|bank"),
    ("AI / tech", r"\bai\b|artificial intelligence|openai|anthropic|chip|tech|data cent|musk|spacex|social media"),
    ("China / Asia", r"china|beijing|xi jinping|taiwan|japan|korea|india|modi|asia"),
    ("UK / Europe", r"\buk\b|britain|british|starmer|burnham|reform uk|farage|labour|tory|europe|\beu\b|france|germany|macron"),
    ("Canada / Americas", r"canada|carney|mexico|venezuela|brazil|latin america|argentina"),
    ("Climate / energy", r"climate|oil|energy|renewable|solar|emission"),
]
rows = [json.loads(line) for line in open(f"{base}/usable_v1.jsonl")]
c = collections.Counter()
for r in rows:
    text = f"{r['title']} {r['description']}".lower()
    c[next((name for name, pat in BUCKETS if re.search(pat, text)), "Other")] += 1
n = len(rows)
for name, k in c.most_common():
    print(f"{name:40s} {k:5d}  {100 * k / n:4.1f}%")
print("topic label:", collections.Counter(r["primary_topic"] for r in rows).most_common())
months = collections.Counter(r["published_at"][:7] for r in rows)
print("by month:", sorted(months.items()))
