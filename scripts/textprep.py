"""Shared op-ed text prep. A page carries lines the author did not write: related-article headlines,
photo captions, newsletter plugs, copyright lines, bios. They are short and have no sentence-ending
punctuation; the author's own paragraphs almost always end in one."""
import re

_END = re.compile(r"[.?!:\"”’)\]]\s*$")


def is_boilerplate(text: str) -> bool:
    t = text.strip()
    return len(t.split()) < 25 and not _END.search(t)
