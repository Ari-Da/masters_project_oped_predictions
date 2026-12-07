You are building a research dataset that links opinion pieces to the news stories they draw on.

INPUT: {IN} — a JSON list. Each item is one op-ed: key, outlet, title, published, paragraphs (P1.. -> text), peg_phrase, events (the news events the op-ed refers to: id, para, phrase, sentence, historical), and candidates (news stories from our archive: c label C01.., date, title, summary), in date order.

TASK. For each op-ed, decide which candidate stories report the events the op-ed refers to.

1. For every event: list the candidates that report THAT SPECIFIC event — the same happening, not the same topic. A story about a different strike, a different vote, or an earlier round of the same dispute is not a match. Several candidates may report the same event (the archive holds near-duplicate stories); list them all. Status is "matched" if at least one candidate reports it, "not_covered" if none does, "historical" if the event is marked historical (do not match those).
2. extra: any candidate the op-ed clearly draws on that none of the events covers — give the paragraph and the verbatim sentence (at most 30 words) where the op-ed uses it. Leave empty if none; do not stretch.
3. peg: the candidate that reports the event that prompted the piece (see peg_phrase and the opening paragraphs), or null if no candidate does.

Judge only from the op-ed text and the candidate titles and summaries. Being thorough matters more than being fast: check every event against every candidate whose date and subject could fit.

OUTPUT: write {OUT} as a JSON list, one object per op-ed, same order, copying key and c labels exactly as given (never invent a label):
[{"key": "O1", "peg": "C12", "events": [{"id": "E1", "status": "matched", "match": ["C07", "C09"]}, {"id": "E2", "status": "not_covered", "match": []}], "extra": [{"c": "C03", "para": "P6", "sentence": "..."}]}]

Write the file with one Write call once every op-ed is done. Reply only with the number of op-eds written and how many events were matched, not_covered and historical.
