"""Build the public copy of the presentation page: same page, op-ed text cut to excerpts.

    python3 scripts/build_public_site.py deliverable/site <dest dir>

The local page (deliverable/site) shows every op-ed in full, which is fine on a laptop but would republish paywalled
articles on a public URL. The public copy keeps everything else (scores, rankings, the agent replay) and reduces op-ed
text to the sentences that are cited:
  - featured agent run: only the sentences holding a tagged reference, per paragraph, joined with "…"
  - test op-eds: no paragraphs at all (the page then hides "Show the paragraph it comes from"; the cited sentence
    itself is already on the card)
data.json gets "excerpts": true, which makes the page say so in the op-ed column and the footer.
"""
import json
import re
import shutil
import sys
from pathlib import Path

SRC, DEST = Path(sys.argv[1]), Path(sys.argv[2])


def norm(s):  # same as the page's locate(): equal-length substitutions, so offsets carry over
    return re.sub(r"\s", " ", s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"'))


def locate(para, sent):  # the page's locate(), so excerpts contain exactly what the page highlights
    p, q = norm(para), re.sub(r" +", " ", norm(sent))
    q = re.sub(r"[.…]+$", "", q).strip()
    i = p.find(q)
    if i < 0:
        i = p.find(q[:40])
        return None if i < 0 else (i, min(len(p), i + len(q)))
    return i, i + len(q)


def sentence_bounds(text):
    ends = [m.end() for m in re.finditer(r"[.!?…][\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])", text)]
    starts = [0] + ends
    return list(zip(starts, ends + [len(text)]))


def excerpt(text, sentences):
    spans = [at for s in sentences if (at := locate(text, s))]
    keep = sorted({(a, b) for a, b in sentence_bounds(text) for x, y in spans if a < y and x < b})
    if not keep:
        return None
    out, prev = [], 0
    for a, b in keep:
        piece = text[a:b].strip()
        out.append(("… " if a > prev else "") + piece)
        prev = b
    s = " ".join(out)
    return s + (" …" if prev < len(text.rstrip()) else "")


d = json.loads((SRC / "data.json").read_text())
f = d["featured"]
by_para = {}
for r in f["refs"]:
    by_para.setdefault(r["para"], []).append(r["sentence"])
full_words = sum(len(t.split()) for t in f["paras"].values())
f["paras"] = {pid: ex for pid, t in f["paras"].items() if pid in by_para and (ex := excerpt(t, by_para[pid]))}
kept_words = sum(len(t.split()) for t in f["paras"].values())
missing = [r["id"] for r in f["refs"] if not any(locate(t, r["sentence"]) for t in f["paras"].values())]
assert not missing, f"references lost from the excerpts: {missing}"
print(f"featured op-ed: {kept_words} of {full_words} words kept, {len(f['paras'])} paragraphs, every reference still found")
for op in d["opeds"].values():
    op["paras"] = {}
d["excerpts"] = True

DEST.mkdir(parents=True, exist_ok=True)
(DEST / "data.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
shutil.copy(SRC / "index.html", DEST / "index.html")
shutil.copytree(SRC / "fonts", DEST / "fonts", dirs_exist_ok=True)
shutil.copytree(SRC / "img", DEST / "img", dirs_exist_ok=True)
print(f"wrote {DEST} (data.json {(DEST / 'data.json').stat().st_size / 1e6:.1f} MB)")
