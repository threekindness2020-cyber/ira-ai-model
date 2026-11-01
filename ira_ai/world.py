"""World memory — a confidence-weighted model of his world, not a transcript.

The 2026 memory literature agrees on the shape and disagrees only on the mechanism:

  * persona signals must stay **traceable to the evidence** that supports or revises them (PGMem),
    because a preference stored flat cannot be told apart from a preference he has since corrected;
  * every belief needs a **confidence weight**, not a binary commit, and ambiguous evidence belongs
    in a waiting room rather than in the profile (PreCoMem's MAINTAIN / PROFILE / CORRECT);
  * emotional history belongs **tagged into the memory**, not in a separate affect module — an
    extra emotion state machine measurably added nothing once the memory carried the affect
    (ZifaMem).

So: each entry carries a confidence, the evidence that put it there, and when it was last confirmed.
A contradicting statement does not overwrite — it **decays** the old belief and records the conflict,
because he is allowed to change his mind and she is not allowed to forget that he did.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field

CONFIRM = 0.15          # agreement raises confidence
CONTRADICT = 0.30       # one contradiction must NOT flip a belief: it makes it provisional
PROFILE_BELOW = 0.5     # anything under this is a hypothesis, and is labelled as one


@dataclass
class Belief:
    key: str
    value: str
    kind: str = "fact"          # person | project | preference | fact | habit
    confidence: float = 0.7
    evidence: list = field(default_factory=list)
    confirmed_at: float = 0.0
    created_at: float = 0.0

    @property
    def provisional(self) -> bool:
        return self.confidence < PROFILE_BELOW


class World:
    def __init__(self, path: str = ""):
        self.path = path
        self.beliefs: dict = {}

    # -- persistence ---------------------------------------------------------
    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump({k: asdict(v) for k, v in self.beliefs.items()}, open(self.path, "w"), indent=1)

    def load(self) -> "World":
        if self.path and os.path.exists(self.path):
            for k, d in json.load(open(self.path)).items():
                self.beliefs[k] = Belief(**d)
        return self

    # -- write ---------------------------------------------------------------
    def observe(self, key: str, value: str, kind: str = "fact", source: str = "conversation",
                now: float | None = None) -> Belief:
        """MAINTAIN / PROFILE / CORRECT, decided by whether the new value agrees with the old."""
        now = time.time() if now is None else now
        key = _norm(key)
        old = self.beliefs.get(key)
        if old is None:
            b = Belief(key, value, kind, 0.6, [source], now, now)
            self.beliefs[key] = b
            return b
        if _same(old.value, value):
            old.confidence = min(1.0, old.confidence + CONFIRM)
            old.confirmed_at = now
            old.evidence.append(source)
            return old
        # disagreement: record it, decay the old belief, and keep BOTH values visible in the evidence
        old.confidence = max(0.05, old.confidence - CONTRADICT)
        old.evidence.append(f"conflict:{source}:{value}")
        if old.confidence < 0.25:
            old.value = value
            old.confidence = 0.5
            old.confirmed_at = now
        return old

    def remember(self, text: str, now: float | None = None) -> list:
        """Pull explicit facts out of a sentence: 'my birthday is ...', 'I work on ...'."""
        now = time.time() if now is None else now
        found = []
        patterns = (
            # Case-insensitivity is SCOPED to the literal phrase. Passing re.I to the whole
            # pattern also made [A-Z] match lowercase, so "my name is Aryan and I am building…"
            # captured "Aryan and" — a name with a conjunction in it.
            (r"(?i:my name is) ([A-Z][a-zA-Z'\u2019-]{1,20}(?:\s[A-Z][a-zA-Z'\u2019-]{1,20})?)",
             "person:name", "person"),
            (r"(?i:i(?:'m| am) (?:working on|building)) ([\w .'-]{3,60})", "project", "project"),
            (r"(?i:my birthday is) ([\w ,/-]{3,30})", "person:birthday", "person"),
            (r"(?i:i (?:like|love|prefer)) ([\w .'-]{3,60})", "preference", "preference"),
            (r"(?i:i (?:hate|dislike|can't stand)) ([\w .'-]{3,60})", "dislike", "preference"),
            (r"(?i:i work (?:at|for)) ([\w .&'-]{2,40})", "work", "fact"),
        )
        for pat, key, kind in patterns:
            for m in re.finditer(pat, text):
                found.append(self.observe(key, m.group(1).strip(" .,"), kind, "stated", now))
        return found

    # -- read ----------------------------------------------------------------
    def recall(self, text: str, limit: int = 4) -> list:
        t = _words(text)
        scored = []
        for b in self.beliefs.values():
            overlap = len(t & _words(b.value + " " + b.key))
            if overlap:
                scored.append((overlap * b.confidence, b))
        scored.sort(key=lambda kv: -kv[0])
        return [b for _, b in scored[:limit]]

    def brief(self, limit: int = 5) -> str:
        if not self.beliefs:
            return ""
        ranked = sorted(self.beliefs.values(), key=lambda b: -b.confidence)[:limit]
        bits = []
        for b in ranked:
            mark = " (unconfirmed)" if b.provisional else ""
            bits.append(f"{b.key.replace(':', ' ')}: {b.value}{mark}")
        return "; ".join(bits)


def _norm(k: str) -> str:
    return re.sub(r"\s+", " ", k.strip().lower())


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9']{3,}", s.lower())}


def _same(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    return len(wa & wb) / max(1, len(wa | wb)) > 0.5
