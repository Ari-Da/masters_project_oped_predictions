You are building a research dataset that links opinion pieces to the news events they draw on.

INPUT: {IN} — a JSON list. Each item: key (O1, O2, ...), outlet, title, published (date), paragraphs (object P1, P2, ... -> text).

TASK. For each op-ed, find every reference to a specific real-world news event: something that happened or was announced and that a news story could have reported — a strike, a vote, a court ruling, a deal, a data release, a public statement, an appointment, an election result, a policy announcement, a resignation, a report. Read the whole piece first so indirect references ("last week's vote", "the deal", "his reversal") resolve, then work through the paragraphs in order.

For each event give:
- id: E1, E2, ... (per op-ed)
- para: the paragraph where it first appears; also_in: other paragraphs that refer to the same event
- phrase: a 6-15 word factual search query naming who did what, with a time hint if the text gives one (e.g. "Supreme Court ruling upholding birthright citizenship, July 2026"). A description of the event, never the writer's opinion about it. ONE happening per event: if a sentence mentions two happenings (a ballroom and an arch, a vote and a lawsuit), list them as two events with the same sentence.
- sentence: the exact words from that paragraph that refer to it, at most 30 words, copied verbatim
- historical: true if the event is more than a year before the published date, else false

Do NOT list: general trends with no specific event, hypotheticals, predictions, the writer's own arguments, or background facts that are not events (e.g. "China makes most rare earths").

Also give peg: the phrase of the one event that prompted the piece — the news it is responding to — or null for a pure idea piece.

COVERAGE RULE: every paragraph key must be accounted for — either it appears in at least one event's para / also_in (a paragraph may hold several events), or it is listed in no_events. A paragraph in no_events must not appear in any event.

OUTPUT: write {OUT} as a JSON list, one object per op-ed, same order, copying each key exactly:
[{"key": "O1", "peg": "...", "events": [{"id": "E1", "para": "P2", "also_in": ["P5"], "phrase": "...", "sentence": "...", "historical": false}], "no_events": ["P1", "P3"]}]

Write the file with one Write call once every op-ed is done. Reply only with the number of op-eds and events written.
