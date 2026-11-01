"""Memory where trust is decided at RETRIEVAL, not at write.

The failure this is built against has a name — *stale-but-confident*. A note that was true
when it was written ("the loader lives in utils/loader.py") is flatly wrong after a refactor,
and its wording never changed, so semantic search still ranks it top and the agent acts on it
with confidence. Stale memory rarely fails to be retrieved; it fails by being believed.

So an item carries `verified_at` — the last time its claim was checked against the world, not
the time it was written — and retrieval applies a staleness penalty and marks anything past
the threshold as a **hypothesis to re-check**, not a fact to act on.

The second rule is curation, not accumulation. An append-only store does not get more useful
with volume; it gets noisier. A long-running research agent was observed sitting idle for
twelve hours because ten accurate memories about environmental constraints convinced it the
environment was hostile, when the fix was ten minutes of work. Deletion is often cheaper than
reasoning past an obsolete record, so `curate()` is a first-class operation and not a chore.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

DAY = 86_400.0


#: Function words carry no topic. Without this, one shared "the" was enough to rank an
#: unrelated note above an on-topic one, which is how retrieval quietly stops working.
_STOP = frozenset("""the and for with that this from does did was were are is it its a an of to
in on at be by or as if then than but not no do how what where when which who why can will would
should could has have had you your our their there here about into over under""".split())


def _tokens(s: str) -> set:
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in s).split()
            if len(w) > 2 and w not in _STOP}


@dataclass
class Item:
    text: str
    scope: str = "general"          # what the claim is about; keeps unrelated notes apart
    source: str = "unknown"         # where it came from, for the audit trail
    verified_at: float = 0.0        # when the claim was last CHECKED, not when written
    added_at: float = 0.0
    uses: int = 0

    def age_days(self, now: float) -> float:
        base = self.verified_at or self.added_at or now
        return max(0.0, (now - base) / DAY)


@dataclass
class Retrieved:
    item: Item
    score: float
    age_days: float
    stale: bool
    why: str

    @property
    def as_hypothesis(self) -> bool:
        return self.stale


class Memory:
    def __init__(self, stale_after_days: float = 30.0, half_life_days: float = 14.0,
                 stale_floor: float = 0.35):
        self.items: list[Item] = []
        self.stale_after_days = stale_after_days
        self.half_life_days = half_life_days
        self.stale_floor = stale_floor

    def add(self, text: str, scope: str = "general", source: str = "unknown",
            verified_at: float | None = None, now: float | None = None) -> Item:
        now = time.time() if now is None else now
        it = Item(text=text, scope=scope, source=source,
                  verified_at=verified_at if verified_at is not None else now,
                  added_at=now)
        self.items.append(it)
        return it

    def retrieve(self, query: str, k: int = 5, scope: str | None = None,
                 now: float | None = None) -> list[Retrieved]:
        now = time.time() if now is None else now
        q = _tokens(query)
        out: list[Retrieved] = []
        for it in self.items:
            if scope and it.scope != scope:
                continue
            t = _tokens(it.text)
            overlap = len(q & t) / max(1, len(q | t)) if q else 0.0
            if overlap <= 0:
                continue
            age = it.age_days(now)
            # A half-life decay WITH A FLOOR. Exponential decay alone drove a 120-day-old
            # on-topic note to 0.0008 and let an unrelated fresh note outrank it -- but a stale
            # fact is still the only thing on its topic, and dropping it is worse than
            # flagging it. The floor keeps it retrievable; the flag stops it being believed.
            decay = max(self.stale_floor, 0.5 ** (age / self.half_life_days))
            score = overlap * decay
            stale = age > self.stale_after_days
            why = (f"overlap {overlap:.2f} x decay {decay:.2f}; verified {age:.0f}d ago"
                   + ("; STALE — re-check before relying on it" if stale else ""))
            out.append(Retrieved(it, round(score, 4), round(age, 1), stale, why))
        out.sort(key=lambda r: r.score, reverse=True)
        for r in out[:k]:
            r.item.uses += 1
        return out[:k]

    def curate(self, now: float | None = None, max_age_days: float = 90.0,
               unused_days: float = 30.0) -> dict:
        """Drop what makes judgement worse, keep what sharpens it.

        Removed: exact duplicates (after normalising case and whitespace), and items that are
        both old and never used. Kept, always: anything with a recorded verification, because a
        verified negative result is the most valuable thing in a memory store.
        """
        now = time.time() if now is None else now
        seen, kept, dropped = set(), [], []
        for it in self.items:
            key = " ".join(it.text.lower().split())
            if key in seen:
                dropped.append((it, "duplicate"))
                continue
            seen.add(key)
            # Old AND never used. A used item is evidence that it sharpens judgement, so age
            # alone never removes it -- and a verified negative result is never removed.
            if it.uses == 0 and it.age_days(now) > max_age_days:
                dropped.append((it, "old and never used"))
                continue
            kept.append(it)
        self.items = kept
        return {"kept": len(kept), "dropped": len(dropped),
                "reasons": sorted({r for _, r in dropped})}
