You are building a research dataset that links opinion pieces to the news events they draw on.

INPUT: {IN} — one op-ed: token, outlet, title, published (date), paragraphs (P1, P2, ... -> text).

THE ARCHIVE. Our news archive groups articles into EVENTS: an event is a cluster of articles about one real-world happening, identified by an event id. Many events are a single article. The same happening is often split across several events (different outlets, different days of coverage) — when that happens, list every event you confirm, best one first.

TOOLS. Run them with Bash, exactly in this form (no quotes needed around the words; avoid apostrophes):
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py kw   {TOKEN} [--days N] distinctive words
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py vec  {TOKEN} [--days N] a phrase written like a news headline
  ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py open {TOKEN} EVENT_ID
- kw matches words in article headlines (all events). Best for names, places, organisations, numbers.
- vec matches meaning against event headlines (events with two or more articles). Best when the op-ed describes a happening without distinctive names. Phrase the query the way a headline would state the event.
- open shows an event's headlines, outlets and dates, and its summary when it has one. Use it to confirm before you record a match.
- --days limits how far back to look (default and maximum 365, counted back from the op-ed's date). The tools never return anything published after the op-ed.
- Each search lists up to 15 events: id | first day | article count | enriched flag | sample headlines.

TASK.
1. Read the whole op-ed first, so indirect references ("last week's vote", "the deal") resolve.
2. List every reference to a specific real-world news event: something that happened or was announced that news reporting would cover — a strike, a vote, a ruling, a deal, a data release, a poll, a report, a public statement, an appointment, an election result, a policy announcement. One happening per reference: if a sentence mentions two happenings, make two references. Not: general trends, hypotheticals, predictions, the writer's own arguments, background facts that are not events.
3. A reference more than a year before the published date is historical: record it, do not search for it.
4. For every other reference, search until you find the event(s) that report that specific happening, or you are satisfied the archive does not hold it. Use whichever tool fits; if the first attempt fails, rephrase or switch tools. Open an event before recording it. A different happening on the same topic — an earlier round, a different vote, a poll versus the result — is not a match.
5. Name the peg: the reference for the event that prompted the piece, or null for a pure idea piece.

For each match give confidence:
- exact: the event clearly reports the specific happening the sentence refers to
- probable: the same happening, but the headlines are thin or only part of the detail is visible
- unsure: plausibly the same happening, but you cannot tell

OUTPUT: write {OUT} as JSON:
{"token": "{TOKEN}", "peg": "R2", "references": [
  {"id": "R1", "para": "P3", "sentence": "<the op-ed's exact words, at most 30, copied verbatim>",
   "description": "<6-15 word factual description of the happening>",
   "status": "found" | "not_found" | "historical",
   "events": ["<event id>", ...], "confidence": "exact" | "probable" | "unsure" | null}
]}
events is [] and confidence is null unless status is found. Write the file once, when every reference is resolved. Do not write any other file. Reply only with counts: references, found, not_found, historical.
