"""Shared text helpers — moved here to break a circular import between agent and research."""
from __future__ import annotations

import re

STOPWORDS = set("""a an the is are was were be been being of to in on at for with from by as and or
but if then than that this these those it its it's do does did doing have has had having can could
will would should may might must i you he she they we me my your our their what which who whom whose
when where why how much many tell me about please give""".split())


def terms(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9']{3,}", (text or "").lower()) if w not in STOPWORDS}


def grounded_sentences(evidence: str, question: str, limit: int = 2, max_chars: int = 700) -> list:
    """The sentences of the evidence that actually address the question.

    A search result is not an answer. This picks the sentences that share the most content words with
    the question, and returns nothing when none of them do — an empty list is a real result.
    """
    q = terms(question)
    if not q:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", evidence or "") if len(s.strip()) > 30]
    scored = []
    for s in sents:
        hit = len(q & terms(s))
        if hit:
            scored.append((hit, s))
    scored.sort(key=lambda kv: -kv[0])
    out, used = [], 0
    for _, s in scored[:limit]:
        if used + len(s) > max_chars:
            break
        out.append(s)
        used += len(s)
    return out
