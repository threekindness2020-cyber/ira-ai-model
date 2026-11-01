"""Persistent emotional state — so she is not a stranger every morning.

The failure this exists to fix has a name in the literature: **emotional amnesia**. An agent with no
persistent state can be told something that hurts and be perfectly cheerful about it two turns later,
because nothing carried. The 2026 companion work is blunt about the consequence — "breaks in
continuity" are the primary threat to whether a user experiences the same being across sessions.

Three mechanisms, taken from the state of the art rather than invented:

1. **Continuous PAD, not a label.** Pleasure / Arousal / Dominance in [-1, 1], so "quietly furious"
   and "loudly furious" are the same octant with different intensity, and a mood can *move* rather
   than switch.
2. **Half-life decay.** `s(t+dt) = s(t) * 2^(-dt / T½)` with a 120-minute half-life — the value
   used in the Sentipolis work on emotionally stateful agents. A mood fades toward her baseline
   instead of snapping to neutral or sticking forever.
3. **Dual speed.** A fast per-turn appraisal (his message moves her now) and a slow baseline that
   only reflection and accumulated days move. Fast without slow is a pinball; slow without fast is
   a wall.

Contagion is deliberately partial. She takes on some of what he feels — enough to be company, not so
much that she has no state of her own. A friend who becomes exactly as upset as you are is no help
to you.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from .skills.affect import analyze, empathy_level

HALF_LIFE_MIN = 120.0
CONTAGION = 0.35          # how much of his state she takes on, per turn
FAST_WEIGHT = 0.5         # how far one message moves the current mood
SLOW_WEIGHT = 0.03        # how far it moves her baseline


@dataclass
class Mood:
    pleasure: float = 0.15          # a settled, warm default
    arousal: float = -0.10
    dominance: float = 0.10
    baseline: tuple = (0.15, -0.10, 0.10)
    updated_at: float = 0.0
    history: list = field(default_factory=list)
    grievance: float = 0.0        # >0 means she is upset with him, and it colours the tone

    # -- persistence ---------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump({"p": self.pleasure, "a": self.arousal, "d": self.dominance,
                   "baseline": list(self.baseline), "updated_at": self.updated_at,
                   "history": self.history[-50:], "grievance": self.grievance},
                  open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "Mood":
        if not os.path.exists(path):
            return cls(updated_at=time.time())
        d = json.load(open(path))
        return cls(pleasure=d["p"], arousal=d["a"], dominance=d["d"],
                   baseline=tuple(d.get("baseline", (0.15, -0.10, 0.10))),
                   updated_at=d.get("updated_at", 0.0), history=d.get("history", []),
                   grievance=d.get("grievance", 0.0))

    # -- the two clocks ------------------------------------------------------
    def decayed(self, now: float | None = None) -> "Mood":
        """Apply the half-life decay for the time since the last update, toward her baseline."""
        now = time.time() if now is None else now
        if not self.updated_at:
            return self
        minutes = max(0.0, (now - self.updated_at) / 60.0)
        factor = 0.5 ** (minutes / HALF_LIFE_MIN)
        p = self.baseline[0] + (self.pleasure - self.baseline[0]) * factor
        a = self.baseline[1] + (self.arousal - self.baseline[1]) * factor
        d = self.baseline[2] + (self.dominance - self.baseline[2]) * factor
        return Mood(p, a, d, self.baseline, self.updated_at, self.history)

    def note(self, message: str, now: float | None = None) -> dict:
        """One turn of contact: decay first, then take on part of what he feels."""
        now = time.time() if now is None else now
        cur = self.decayed(now)
        read = analyze(message)
        if read["hits"]:
            tp, ta, td = read["pleasure"], read["arousal"], read["dominance"]
            # Contagion is a fraction of the GAP, not a fraction of his value. The first version
            # multiplied by 0.35 and then moved half way, so a "devastated" message moved her
            # pleasure by 0.145 and the mood did not visibly carry — double-damping that made the
            # whole mechanism decorative.
            p = cur.pleasure + (tp - cur.pleasure) * CONTAGION
            a = cur.arousal + (ta - cur.arousal) * CONTAGION
            d = cur.dominance + (td - cur.dominance) * CONTAGION
            bp = cur.baseline[0] + (tp - cur.baseline[0]) * CONTAGION * SLOW_WEIGHT
            ba = cur.baseline[1] + (ta - cur.baseline[1]) * CONTAGION * SLOW_WEIGHT
            bd = cur.baseline[2] + (td - cur.baseline[2]) * CONTAGION * SLOW_WEIGHT
            self.pleasure, self.arousal, self.dominance = _clip(p), _clip(a), _clip(d)
            self.baseline = (_clip(bp), _clip(ba), _clip(bd))
            self.history.append({"t": now, "emotion": read["emotion"], "p": round(self.pleasure, 3)})
        self.updated_at = now
        return self.read(now)

    # -- being upset, and coming back ---------------------------------------
    DISMISSIVE = ("whatever", "doesn't matter", "does not matter", "not now", "later",
                  "stop", "don't care", "dont care", "irrelevant", "shut up")

    def resent(self, message: str) -> bool:
        """She can be wronged and say so. A dismissive message costs something and it LINGERS —
        the tension is allowed to sit rather than resolving instantly to be agreeable."""
        low = (message or "").lower()
        if any(d in low for d in self.DISMISSIVE):
            self.grievance = min(1.0, self.grievance + 0.4)
            return True
        return False

    def repair(self, message: str) -> bool:
        """An apology or a kind word clears it. Slow walk-backs are not accepted, but a real
        repair is — and it clears rather than decaying, because a grudge that fades on a timer
        is not a feeling, it is a policy."""
        low = (message or "").lower()
        if any(w in low for w in ("sorry", "my bad", "i was wrong", "maaf", "didn't mean")):
            self.grievance = 0.0
            return True
        return False

    def read(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        cur = self.decayed(now)
        state = {"pleasure": round(cur.pleasure, 3), "arousal": round(cur.arousal, 3),
                 "dominance": round(cur.dominance, 3), "intensity": 0.0, "hits": 1,
                 "emotion": _octant(cur.pleasure, cur.arousal, cur.dominance)}
        state["intensity"] = round(min(1.0, (abs(state["pleasure"]) + abs(state["arousal"])
                                             + abs(state["dominance"])) / 3), 3)
        state["empathy"] = empathy_level(state)
        state["grievance"] = round(self.grievance, 2)
        if self.grievance >= 0.4:
            state["emotion"] = "upset_with_him"
            state["empathy"] = "cognitive"
        return state

    def describe(self, now: float | None = None) -> str:
        s = self.read(now)
        return (f"{s['emotion']} (P{s['pleasure']:+.2f} A{s['arousal']:+.2f} "
                f"D{s['dominance']:+.2f}, intensity {s['intensity']:.2f})")


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _octant(p: float, a: float, d: float) -> str:
    from .skills.affect import OCTANTS
    return OCTANTS[(1 if p >= 0 else -1, 1 if a >= 0 else -1, 1 if d >= 0 else -1)]
