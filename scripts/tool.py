#!/usr/bin/env python3
"""Harness client (stdlib only). Usage, from an agent:
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py kw   T03 [--days N] word word word
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py vec  T03 [--days N] a descriptive phrase
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py open T03 EVENT_ID
--days may appear anywhere after the token (agents sometimes put it last).
"""
import sys
import urllib.parse
import urllib.request

mode, op, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
params = {"op": op}
if "--days" in rest:
    i = rest.index("--days")
    if i + 1 < len(rest):
        params["days"] = rest[i + 1]
    rest = rest[:i] + rest[i + 2:]
if mode == "open":
    params["event"] = rest[0] if rest else ""
else:
    params["q"] = " ".join(rest)
url = f"http://127.0.0.1:8792/{mode}?" + urllib.parse.urlencode(params)
print(urllib.request.urlopen(url, timeout=120).read().decode(), end="")
