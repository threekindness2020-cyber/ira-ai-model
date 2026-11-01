"""Episodic memory and the storyline — what happened, not just what is true.

Two different stores, deliberately kept apart:

  * `World` holds **beliefs** — "he is building ira-ai-model", confidence-weighted, no timeline.
  * `Episodes` holds **what happened** — one record per session, summarised, dated, with the moment
    the feeling peaked.

Collapsing those two is the mistake the memory literature keeps flagging: a flat profile cannot say
*when* something happened, and a transcript cannot say what mattered. The 2026 companion work found
that users describe continuity as "memory continuity" and "an ongoing storyline" — and that the
primary threat to the experience is a **break** in it.

**Promotion rule.** A session summary is promoted to long-term memory when either its importance
clears a threshold *or* it contained an emotional peak — the rule used in the ZifaMem work, and the
right one: a quiet Tuesday is forgettable, a quiet Tuesday that broke him is not.

**Callbacks.** The storyline is only half of it. A friend references the past at the right moment
("like last Tuesday, when you—"), so an episode can be retrieved by topic and surfaced as a callback
rather than a chronology.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

from .summarize import summarise

PROMOTE_IMPORTANCE = 0.45     # above this, a session is worth keeping forever
PEAK_THRESHOLD = 0.55         # ... and so is any session with a real emotional peak
STORYLINE_DAYS = 7


@dataclass
class Episode:
    day: str                       # YYYY-MM-DD
    summary: str = ""
    turns: int = 0
    peak: dict = field(default_factory=dict)      # {"emotion","pleasure","arousal","dominance"}
    importance: float = 0.0
    topics: list = field(default_factory=list)
    facts: list = field(default_factory=list)     # world keys touched
    promoted: bool = False
    created_at: float = 0.0

    @property
    def peak_intensity(self) -> float:
        p = self.peak or {}
        return float(p.get("intensity", 0.0))


class Episodes:
    def __init__(self, path: str = ""):
        self.path = path
        self.by_day: dict = {}

    # -- persistence ---------------------------------------------------------
    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump({d: asdict(e) for d, e in self.by_day.items()}, open(self.path, "w"), indent=1)

    def load(self) -> "Episodes":
        if self.path and os.path.exists(self.path):
            for d, blob in json.load(open(self.path)).items():
                self.by_day[d] = Episode(**blob)
        return self

    # -- write ---------------------------------------------------------------
    def record(self, turns: list, *, peak: dict | None = None, facts: list | None = None,
               day: str = "", now: float | None = None, max_sentences: int = 3) -> Episode:
        """Close a session: summarise it, score it, and decide whether it is worth keeping."""
        now = time.time() if now is None else now
        day = day or time.strftime("%Y-%m-%d", time.localtime(now))
        # join turns with a full stop: without it a summary of three turns reads as one run-on
        # sentence, and the sentence scorer cannot tell where one thought ended
        text = ". ".join(t.strip().rstrip(".!?") for t in turns if t and t.strip())
        text = (text + ".") if text else ""
        ep = Episode(day=day, turns=len(turns), peak=dict(peak or {}), facts=list(facts or []),
                     created_at=now)
        if not text:
            ep.summary, ep.importance = "", 0.0
        else:
            # salience: sentences from a session that had a peak are more likely to be the ones
            # remembered, so the summariser is told where the feeling was highest
            sal = {}
            if peak and peak.get("intensity", 0) >= PEAK_THRESHOLD:
                sal = {i: 1.0 for i in range(0, len(turns))}
            ep.summary = summarise(text, max_sentences, salience=sal)
            density = min(1.0, len(text) / 600.0)             # a two-line hello is not a day
            ep.importance = round(min(1.0, 0.55 * density
                                      + 0.25 * min(1.0, len(ep.facts) / 3.0)
                                      + 0.20 * ep.peak_intensity), 3)
        ep.topics = _topics(ep.summary)
        ep.promoted = ep.importance >= PROMOTE_IMPORTANCE or ep.peak_intensity >= PEAK_THRESHOLD
        # a day is one record: a second session on the same day extends it rather than replacing it
        old = self.by_day.get(day)
        if old and old.summary and ep.summary:
            ep.summary = f"{old.summary} {ep.summary}"
            ep.turns += old.turns
            ep.facts = sorted(set(ep.facts) | set(old.facts))
            ep.importance = max(ep.importance, old.importance)
            ep.promoted = ep.promoted or old.promoted
            ep.topics = sorted(set(ep.topics) | set(old.topics))
        self.by_day[day] = ep
        return ep

    # -- read ----------------------------------------------------------------
    def recent(self, days: int = STORYLINE_DAYS) -> list:
        return [self.by_day[d] for d in sorted(self.by_day)[-days:]]

    def storyline(self, days: int = STORYLINE_DAYS) -> str:
        """The narrative, oldest first, with the emotional weight of each day attached."""
        eps = [e for e in self.recent(days) if e.summary]
        if not eps:
            return ""
        lines = []
        for e in eps:
            mood = e.peak.get("emotion")
            tag = f" [{mood}]" if mood and e.peak_intensity >= 0.35 else ""
            lines.append(f"{e.day}{tag}: {e.summary}")
        return "\n".join(lines)

    def callback(self, text: str, limit: int = 1) -> list:
        """Episodes worth referencing now — by topic overlap, not by date."""
        want = set(_topics(text))
        if not want:
            return []
        scored = []
        for e in self.by_day.values():
            if not e.summary:
                continue
            overlap = len(want & set(e.topics))
            if overlap:
                scored.append((overlap * (0.5 + e.importance), e))
        scored.sort(key=lambda kv: -kv[0])
        return [e for _, e in scored[:limit]]

    def last_peak(self, days: int = STORYLINE_DAYS) -> dict:
        eps = [e for e in self.recent(days) if e.peak]
        if not eps:
            return {}
        return max(eps, key=lambda e: e.peak_intensity).peak


def _topics(text: str, k: int = 6) -> list:
    from .summarize import words
    from collections import Counter
    return [w for w, _ in Counter(words(text)).most_common(k)]
