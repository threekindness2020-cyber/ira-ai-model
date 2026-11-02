"""Research as a state, not a single search — decompose, gather, check gaps, synthesise.

The one-hop loop already in `agent.py` answers "what is X" by searching once and grounding the
sentences. That is not research, and the difference is not depth of reading: it is that a real
investigation has *parts*, some of which fail, and an answer that has to account for which parts it
actually covered.

Three disciplines taken from the deep-research literature, each of which is structural here rather
than aspirational:

1. **A citation is a retrieved document, never generated text.** Reported failure rates for
   hallucinated citation URLs in deep-research agents run 3–13%, and the cause is always the same:
   the reference list is written by the model. Here `Evidence.source` is copied from a tool result, and
   `synthesize()` can only cite sources that exist in the evidence store. There is no code path that
   can produce a URL from nothing.
2. **The plan is mutable and the gaps are computable.** Each sub-question carries a status, so
   "what did I fail to find out" is a query over the state rather than a feeling.
3. **Contradiction is recorded, not averaged.** When two sources give different numbers for the same
   term, both are kept and the conflict is reported. Averaging a disagreement is how a wrong number
   gets a confident citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutil import grounded_sentences, terms
from .privacy import Dest, audit_line, classify_text, may_share, redact

ASPECTS = {
    "what": ["definition", "what it is"],
    "who": ["the people involved"],
    "when": ["the timeline"],
    "where": ["the location"],
    "why": ["the reason or cause"],
    "how": ["the mechanism"],
    "how many": ["the quantity"],
    "compare": ["how the options differ"],
    "versus": ["how the options differ"],
    "vs": ["how the options differ"],
}


@dataclass
class Evidence:
    claim: str
    source: str                 # a URL that a TOOL returned
    subquestion: str = ""
    strength: float = 0.5

    def __str__(self) -> str:
        return f"{self.claim} [{self.source}]"


@dataclass
class SubQuestion:
    text: str
    queries: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    status: str = "open"        # open | covered | failed

    @property
    def covered(self) -> bool:
        return bool(self.evidence)


@dataclass
class ResearchState:
    question: str
    subquestions: list = field(default_factory=list)
    contradictions: list = field(default_factory=list)
    queries_run: int = 0
    budget: int = 6
    trace: list = field(default_factory=list)

    def gaps(self) -> list:
        return [s for s in self.subquestions if not s.covered]

    def citations(self) -> list:
        seen, out = set(), []
        for s in self.subquestions:
            for e in s.evidence:
                if e.source and e.source not in seen:
                    seen.add(e.source)
                    out.append(e.source)
        return out

    def coverage(self) -> float:
        if not self.subquestions:
            return 0.0
        return round(sum(1 for s in self.subquestions if s.covered) / len(self.subquestions), 2)


def decompose(question: str, max_parts: int = 3) -> list:
    """Split a question into independently answerable parts.

    Deterministic on purpose: a decomposition that cannot be inspected cannot be corrected, and the
    parts are what the coverage number is computed over.
    """
    q = (question or "").strip().rstrip("?")
    parts = []
    for chunk in re.split(r"\s+and\s+|\s*;\s*|\s*\?\s*", q, flags=re.I):
        chunk = chunk.strip()
        if len(chunk.split()) >= 2:
            parts.append(chunk)
    if not parts:
        parts = [q or question]
    # add an aspect sub-question when the question names a comparison or a mechanism
    low = q.lower()
    for key, asks in ASPECTS.items():
        if key in low and len(parts) < max_parts:
            parts.append(f"{parts[0]} — {asks[0]}")
            break
    return [SubQuestion(text=p, queries=[p]) for p in parts[:max_parts]]


def gather(state: ResearchState, tools, *, per_question: int = 1) -> ResearchState:
    """Search each open sub-question. Evidence only ever comes from a tool result."""
    for sq in state.subquestions:
        if sq.covered:
            continue
        if state.queries_run >= state.budget:
            break                    # the budget is a limit on the whole investigation, not per part
        if not sq.queries:
            sq.queries = [sq.text]   # a sub-question built by hand still has a query
        for query in sq.queries[:per_question]:
            if state.queries_run >= state.budget:
                break
            state.queries_run += 1
            data = classify_text(query)
            privacy = may_share(data=data, dest=Dest.EXTERNAL_SERVICE)
            if not privacy.allowed:
                state.trace.append({"query": redact(query), "ok": False,
                                    "error": "blocked by privacy policy",
                                    "privacy": audit_line(data, Dest.EXTERNAL_SERVICE, privacy)})
                continue
            res = tools.call("web_search", query=query)
            state.trace.append({"query": redact(query), "ok": res.ok, "error": redact(res.error)})
            if not res.ok or not isinstance(res.data, dict):
                continue
            text = res.data.get("extract") or ""
            url = res.data.get("url") or ""
            cites = grounded_sentences(text, sq.text, limit=2)
            for c in cites:
                sq.evidence.append(Evidence(claim=c, source=url, subquestion=sq.text,
                                            strength=round(len(terms(c)) / max(1, len(terms(sq.text))), 2)))
            if sq.covered:
                sq.status = "covered"
        if not sq.covered:
            sq.status = "failed"
    state.contradictions = find_contradictions(state)
    return state


_NUM = re.compile(r"\b\d[\d,]*\.?\d*\b")


def find_contradictions(state: ResearchState) -> list:
    """Two sources giving different numbers for the same surrounding words is a conflict.

    Kept and reported rather than averaged: an average of a disagreement is a number nobody said.
    """
    out = []
    for sq in state.subquestions:
        nums = []
        for e in sq.evidence:
            for n in _NUM.findall(e.claim):
                nums.append((n, e.source))
        if len(nums) < 2:
            continue
        values = {n for n, _ in nums}
        if len(values) > 1:
            out.append({"subquestion": sq.text, "values": sorted(values),
                        "sources": sorted({s for _, s in nums})})
    return out


def synthesize(state: ResearchState) -> tuple:
    """Assemble the answer from evidence only, and say plainly what is not covered."""
    if not state.subquestions:
        return ("", [])
    lines, cites = [], []
    for sq in state.subquestions:
        if not sq.evidence:
            lines.append(f"{sq.text}: nothing I could reach covered this.")
            continue
        best = sorted(sq.evidence, key=lambda e: -e.strength)[:2]
        body = " ".join(e.claim for e in best)
        url = best[0].source
        if url:
            cites.append(url)
        lines.append(f"{sq.text}: {body}" + (f" (source: {url})" if url else ""))
    if state.contradictions:
        for c in state.contradictions:
            lines.append(f"Conflict on '{c['subquestion']}': sources give {', '.join(c['values'])} "
                         f"— not averaged, both kept.")
    gaps = state.gaps()
    if gaps:
        lines.append(f"Not covered: {', '.join(s.text for s in gaps)}.")
    # the citation list is built from the evidence store, never written by a generator
    allowed = set(state.citations())
    cites = [c for c in cites if c in allowed]
    return ("\n".join(lines), cites)


def investigate(question: str, tools, *, budget: int = 6, rounds: int = 2) -> ResearchState:
    """The loop: decompose, gather, look at what is missing, gather again on the gaps only."""
    state = ResearchState(question=question, subquestions=decompose(question), budget=budget)
    for _ in range(rounds):
        state = gather(state, tools)
        if not state.gaps():
            break
        # a second round asks the gap a different way rather than repeating the same query
        for sq in state.gaps():
            sq.queries = [f"{sq.text} explained", f"{sq.text} overview"]
    return state
