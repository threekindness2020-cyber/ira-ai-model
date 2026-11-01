"""Her library — retrieval over a corpus, so a question can be answered from a page rather than guessed.

WHY THIS AND NOT A BIGGER MODEL. The 61k-parameter language model trained on 8.65 M characters of
Aryan's textbooks beats the bigram by +0.65 nats and still writes "The cells spise of hI which the of
hype is parst". That is not a bug in the training — it is what 61k parameters can hold. Learning
medicine needs orders of magnitude more capacity, so the useful thing at this size is **retrieval**:
find the paragraph that answers the question and quote it, with the book's name attached.

BM25, implemented rather than imported, because the scoring is the part that decides whether the
right paragraph comes back and it should be readable.

  * `Library.add(name, text)` — chunk into passages, index term frequencies
  * `search(query, k)`       — BM25 over passages, with the source name on every hit
  * `answer(query, k)`       — the best passages plus the sentences that actually carry the terms
  * `save()` / `load()`      — the index persists, so building it is not repeated
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

WORD = re.compile(r"[a-z][a-z'-]+")
STOP = frozenset("""a an the of in on at to for from by with without into over under and or but if
then than that this these those is are was were be been being it its as not no nor so such which who
whom whose what when where why how all any both each few more most other some only own same too very
can will just should now also may might must shall do does did done have has had having i you he she
they we me him her them us my your his their our""".split())


def terms(text: str) -> list:
    return [w for w in WORD.findall((text or "").lower()) if w not in STOP and len(w) > 1]


def looks_like_front_matter(block: str) -> bool:
    """A contents page, an index, or a list of headings.

    These pages contain every term in the book and answer none of them, so they win every keyword
    search and produce confident nonsense. The signature is many short lines.
    """
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    short = sum(1 for ln in lines if len(ln) < 42) / len(lines)
    # second signature: contents and index entries do not end sentences
    unterminated = sum(1 for ln in lines if not ln.endswith((".", ":", ";", "!", "?"))) / len(lines)
    avg_len = sum(len(ln) for ln in lines) / len(lines)
    return short > 0.6 or (unterminated > 0.6 and avg_len < 70)


def chunks(text: str, target: int = 700, overlap: int = 120) -> list:
    """Paragraph-shaped passages. Overlapping by a little, because an answer often straddles a break."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "")
             if len(p.strip()) > 80 and not looks_like_front_matter(p)]
    out, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 <= target:
            buf = f"{buf}\n{p}" if buf else p
        else:
            if buf:
                out.append(buf)
            buf = p if len(p) <= target else p[:target]
    if buf:
        out.append(buf)
    if overlap and len(out) > 1:
        merged = []
        for i, c in enumerate(out):
            tail = out[i - 1][-overlap:] if i else ""
            merged.append((tail + " " + c).strip() if tail else c)
        out = merged
    return out


def _prose_score(sentence: str) -> float:
    """How much this reads like prose rather than a heading or a contents list.

    A table of contents contains every term in the book and answers none of them, so overlap alone
    picks headings. Prose is long, ends in a full stop, and is mostly lower-case words.
    """
    words = sentence.split()
    if len(words) < 8:
        return 0.0
    lower = sum(1 for w in words if w[:1].islower()) / len(words)
    ends = 1.0 if sentence.rstrip().endswith((".", ";")) else 0.3
    return lower * ends * min(1.0, len(words) / 25)


def _best_sentence(passage: str, query_terms: set) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) > 40]
    if not sents:
        return ""

    def score(s):
        overlap = len(query_terms & set(terms(s)))
        return overlap * 2.0 + _prose_score(s)
    return max(sents, key=score)


@dataclass
class Hit:
    source: str
    passage: str
    score: float
    index: int

    def as_dict(self) -> dict:
        return {"source": self.source, "score": round(self.score, 3), "index": self.index,
                "passage": self.passage}


@dataclass
class Library:
    k1: float = 1.4
    b: float = 0.72
    docs: list = field(default_factory=list)      # [{source, passages:[str]}]
    seen: set = field(default_factory=set)        # content hashes, so one book counts once
    df: Counter = field(default_factory=Counter)
    n_passages: int = 0
    avg_len: float = 0.0

    # -- building -------------------------------------------------------------
    def add(self, source: str, text: str) -> int:
        import hashlib
        digest = hashlib.sha1((text or "").encode("utf-8", "replace")).hexdigest()
        if digest in self.seen:
            return 0                              # the same book under a second name is not new text
        self.seen.add(digest)
        parts = chunks(text)
        if not parts:
            return 0
        for p in parts:
            for t in set(terms(p)):
                self.df[t] += 1
        self.docs.append({"source": source, "passages": parts})
        self.n_passages += len(parts)
        total = sum(len(terms(p)) for d in self.docs for p in d["passages"])
        self.avg_len = total / max(1, self.n_passages)
        return len(parts)

    # -- searching ------------------------------------------------------------
    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_passages - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 5, source: str = "") -> list:
        q = terms(query)
        if not q or not self.docs:
            return []
        scored = []
        for d in self.docs:
            if source and source.lower() not in d["source"].lower():
                continue
            for i, p in enumerate(d["passages"]):
                pt = Counter(terms(p))
                length = sum(pt.values())
                s = 0.0
                for t in q:
                    f = pt.get(t, 0)
                    if not f:
                        continue
                    denom = f + self.k1 * (1 - self.b + self.b * length / max(1e-9, self.avg_len))
                    s += self._idf(t) * (f * (self.k1 + 1)) / denom
                if s > 0:
                    scored.append(Hit(d["source"], p, s, i))
        scored.sort(key=lambda h: -h.score)
        return scored[:k]

    def answer(self, query: str, k: int = 3) -> dict:
        hits = self.search(query, k=k)
        if not hits:
            return {"query": query, "found": False, "hits": [],
                    "says": "nothing in the library matches that"}
        q = set(terms(query))
        picked = []
        for h in hits:
            best = _best_sentence(h.passage, q)
            picked.append({"source": h.source, "score": round(h.score, 3), "sentence": best})
        return {"query": query, "found": True, "hits": picked,
                "says": f"{len(picked)} passages in {len({p['source'] for p in picked})} book(s)"}

    # -- persistence ----------------------------------------------------------
    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        json.dump({"docs": self.docs, "df": dict(self.df), "n": self.n_passages,
                   "avg": self.avg_len}, open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "Library":
        d = json.load(open(path))
        return cls(docs=d["docs"], df=Counter(d["df"]), n_passages=d["n"], avg_len=d["avg"])

    def stats(self) -> dict:
        return {"books": len(self.docs), "passages": self.n_passages,
                "terms": len(self.df), "avg_passage_terms": round(self.avg_len, 1)}
