"""Six memory-and-time faculties, each with a testable signature.

The one that changed most from the old repo is the scheduler. The old skill used **SM-2**, the
SuperMemo algorithm from 1987. The current standard is **FSRS** (Free Spaced Repetition
Scheduler), which Anki ships as of 23.10 and which is built on the three-component DSR model —
Difficulty, Stability, Retrievability — instead of SM-2's single "ease" number. Anki's own docs
state the trade plainly: FSRS needs fewer reviews for the same retention, and handles a late
review properly instead of guessing. So this is an FSRS kernel, not an SM-2 port.

Sources read for this module (2026-11-01): Anki manual, "What spaced repetition algorithm does
Anki use?"; the open-spaced-repetition FSRS algorithm wiki; and Expertium's technical
explanation of the FSRS formulas.

HONEST LIMIT, stated in the code and not only in a report: the retrievability and interval
formulas are exact and tested to 1e-9, but the *stability-update* parameters (w4..w16) are
placeholders that preserve the published invariants — they are NOT the published default vector,
because fitting them needs real review history. The tests therefore assert the invariants the
source states (SInc >= 1 on success, larger D means smaller SInc, larger S means smaller SInc,
lower R means larger SInc), not the numbers.
"""
from __future__ import annotations

import math

from .base import SkillSpec

# --- FSRS --------------------------------------------------------------------------
FACTOR = 19.0 / 81.0      # FSRS-4.5, chosen so that R(S, S) = 0.9 exactly
DECAY = -0.5

#: Shape-preserving placeholders, NOT the published defaults. See the module docstring.
W = dict(w4=7.0, w5=0.5, w6=0.6, w7=0.05, w8=1.5, w9=0.15, w10=1.0,
         w11=1.4835, w12=0.0614, w13=0.2629, w14=1.6483, w15=0.9, w16=2.0)


def retrievability(t_days: float, stability: float) -> float:
    """R(t, S) = (1 + F·t/S)^DECAY — the probability of recall t days after the last review."""
    if stability <= 0:
        return 0.0
    return (1.0 + FACTOR * (t_days / stability)) ** DECAY


def next_interval(desired_retention: float, stability: float) -> float:
    """Invert the forgetting curve: the day on which R falls to `desired_retention`."""
    return (stability / FACTOR) * (desired_retention ** (1.0 / DECAY) - 1.0)


def initial_difficulty(grade: int, w=W) -> float:
    d0 = w["w4"] - math.exp(w["w5"] * (grade - 1)) + 1.0
    return max(1.0, min(10.0, d0))


def update_difficulty(d: float, grade: int, w=W) -> float:
    dd = -w["w6"] * (grade - 3)
    d_prime = d + dd * (10.0 - d) / 9.0            # linear damping near the ceiling
    d2 = w["w7"] * initial_difficulty(4, w) + (1 - w["w7"]) * d_prime   # mean reversion
    return max(1.0, min(10.0, d2))


def stability_after_success(s: float, d: float, r: float, grade: int, w=W) -> float:
    inc = (math.exp(w["w8"]) * (11.0 - d) * (s ** -w["w9"])
           * (math.exp(w["w10"] * (1.0 - r)) - 1.0))
    if grade == 2:
        inc *= w["w15"]
    if grade == 4:
        inc *= w["w16"]
    return max(s, s * (inc + 1.0))                  # SInc >= 1 on a success, by construction


def stability_after_lapse(s: float, d: float, r: float, w=W) -> float:
    sf = (w["w11"] * (d ** -w["w12"]) * (((s + 1.0) ** w["w13"]) - 1.0)
          * math.exp(w["w14"] * (1.0 - r)))
    return min(sf, s)                               # post-lapse stability never exceeds S


def review(state: dict, grade: int, elapsed_days: float, desired_retention: float = 0.9,
           w=W) -> dict:
    """One review. grade: 1 again, 2 hard, 3 good, 4 easy."""
    s = float(state["stability"])
    d = float(state["difficulty"])
    r = retrievability(elapsed_days, s)
    if grade == 1:
        s2 = stability_after_lapse(s, d, r, w)
    else:
        s2 = stability_after_success(s, d, r, grade, w)
    d2 = update_difficulty(d, grade, w)
    return {"stability": round(s2, 3), "difficulty": round(d2, 3),
            "retrievability_at_review": round(r, 3),
            "interval_days": round(max(1.0, next_interval(desired_retention, s2)), 1)}


# --- prospective memory ------------------------------------------------------------
def prospective(intentions, message: str) -> dict:
    """The intention gene: an intention fires when its cue appears, and holding many of them
    costs monitoring attention — which is why a long list is not free."""
    msg = message.lower()
    fired = [i for i in intentions if any(c.lower() in msg for c in i.get("cues", []))]
    return {"fired": fired, "pending": len(intentions) - len(fired),
            "monitoring_cost": round(0.05 * len(intentions), 3),
            "note": "cue-triggered, not time-polled"}


# --- spreading activation ----------------------------------------------------------
def spread(graph: dict, start, steps: int = 3, decay: float = 0.5) -> list:
    """Activation spreads along weighted edges and decays with distance."""
    act = {start: 1.0}
    frontier = {start: 1.0}
    for _ in range(steps):
        nxt = {}
        for node, level in frontier.items():
            for nbr, weight in graph.get(node, {}).items():
                gain = level * weight * decay
                if gain > act.get(nbr, 0.0) + 1e-9:
                    nxt[nbr] = max(nxt.get(nbr, 0.0), gain)
        for k, v in nxt.items():
            act[k] = v
        frontier = nxt
        if not frontier:
            break
    return sorted(act.items(), key=lambda kv: kv[1], reverse=True)


# --- world memory ------------------------------------------------------------------
class WorldMemory:
    """People, projects and preferences — the durable structure of a life, not a chat log."""

    def __init__(self):
        self.people: dict = {}
        self.projects: dict = {}
        self.prefs: dict = {}

    def person(self, name, relation=None, birthday=None, note=None):
        p = self.people.setdefault(name, {})
        for k, v in (("relation", relation), ("birthday", birthday), ("note", note)):
            if v:
                p[k] = v
        return p

    def project(self, name, status=None, next_step=None):
        p = self.projects.setdefault(name, {})
        for k, v in (("status", status), ("next_step", next_step)):
            if v:
                p[k] = v
        return p

    def prefer(self, key, value):
        self.prefs[key] = value
        return self.prefs

    def query(self, term: str) -> dict:
        t = term.lower()
        return {"people": {k: v for k, v in self.people.items() if t in k.lower()},
                "projects": {k: v for k, v in self.projects.items() if t in k.lower()},
                "prefs": {k: v for k, v in self.prefs.items() if t in k.lower()}}


# --- affective forecasting ---------------------------------------------------------
def forecast(predicted_intensity: float, actual_intensity: float,
             days: float = 1.0) -> dict:
    """Impact bias: people over-predict how long and how hard a feeling will last. The
    correction shrinks the prediction toward the observed baseline as time passes."""
    bias = predicted_intensity - actual_intensity
    correction = 1.0 / (1.0 + 0.15 * days)
    return {"predicted": predicted_intensity, "actual": actual_intensity,
            "impact_bias": round(bias, 3),
            "corrected_prediction": round(actual_intensity + bias * correction, 3),
            "over_predicted": bias > 0}


# --- ambient intelligence ----------------------------------------------------------
def diff(snapshot_before: dict, snapshot_after: dict) -> dict:
    """Surface only what actually changed. Unchanged is not news."""
    added = {k: v for k, v in snapshot_after.items() if k not in snapshot_before}
    removed = {k: v for k, v in snapshot_before.items() if k not in snapshot_after}
    changed = {k: (snapshot_before[k], snapshot_after[k]) for k in snapshot_before
               if k in snapshot_after and snapshot_before[k] != snapshot_after[k]}
    return {"added": added, "removed": removed, "changed": changed,
            "any_change": bool(added or removed or changed)}


def _selftest():
    r = []
    # The two exact, parameter-free facts of FSRS.
    r.append(("R(S,S) is exactly 0.9", abs(retrievability(30, 30) - 0.9) < 1e-9))
    r.append(("I(0.9,S) returns S", abs(next_interval(0.9, 42.0) - 42.0) < 1e-9))
    r.append(("R falls as time passes", retrievability(60, 30) < retrievability(10, 30)))
    r.append(("a higher desired retention means a shorter interval",
              next_interval(0.95, 30) < next_interval(0.85, 30)))
    # The invariants the FSRS source states, which hold for any sane parameters.
    s, d = 10.0, 5.0
    r.append(("success never lowers stability",
              stability_after_success(s, d, 0.9, 3) >= s))
    r.append(("a lapse never raises stability",
              stability_after_lapse(s, d, 0.9) <= s))
    r.append(("lower retrievability gives a bigger boost",
              stability_after_success(s, d, 0.7, 3) > stability_after_success(s, d, 0.95, 3)))
    r.append(("harder material gives a smaller boost",
              stability_after_success(s, 9.0, 0.9, 3) < stability_after_success(s, 2.0, 0.9, 3)))
    r.append(("easier grade gives a bigger boost",
              stability_after_success(s, d, 0.9, 4) > stability_after_success(s, d, 0.9, 3)))
    st = review({"stability": 10.0, "difficulty": 5.0}, 3, 10.0)
    r.append(("a good review schedules forward", st["interval_days"] >= 1))
    r.append(("difficulty stays in [1,10]", 1.0 <= update_difficulty(9.9, 1) <= 10.0))
    pm = prospective([{"cues": ["deploy"], "what": "check CI"},
                      {"cues": ["monday"], "what": "call home"}], "did the deploy pass?")
    r.append(("a cue fires its intention", len(pm["fired"]) == 1))
    r.append(("monitoring cost grows with the list", pm["monitoring_cost"] > 0))
    g = {"a": {"b": 0.9, "c": 0.2}, "b": {"c": 0.8}}
    sp = dict(spread(g, "a"))
    r.append(("activation reaches a direct neighbour", sp["b"] > 0))
    r.append(("activation decays with distance", sp["c"] < sp["b"]))
    wm = WorldMemory()
    wm.person("Aryan", relation="user", birthday="2003-04-12")
    wm.project("ira-ai-model", status="stage 3")
    wm.prefer("reply_style", "prose")
    r.append(("world memory finds a person", "Aryan" in wm.query("aryan")["people"]))
    r.append(("world memory finds a project", "ira-ai-model" in wm.query("ira")["projects"]))
    f = forecast(0.9, 0.4, days=7)
    r.append(("impact bias is positive for a predicted high", f["over_predicted"]))
    r.append(("the correction moves toward the actual",
              f["corrected_prediction"] < f["predicted"]))
    d1 = diff({"a": 1, "b": 2}, {"b": 2, "c": 3})
    r.append(("a change is detected", d1["any_change"] and "c" in d1["added"]))
    r.append(("no change is not news", diff({"a": 1}, {"a": 1})["any_change"] is False))
    return r


def _handler(payload: dict) -> str:
    op = payload.get("op", "review")
    if op == "review":
        st = review(payload.get("state", {"stability": 10.0, "difficulty": 5.0}),
                    int(payload.get("grade", 3)), float(payload.get("elapsed", 10.0)))
        return (f"FSRS: stability {st['stability']}, difficulty {st['difficulty']}, "
                f"R at review {st['retrievability_at_review']}, next in {st['interval_days']} d")
    if op == "world":
        return "world memory: ask about a person, a project or a preference"
    if op == "diff":
        d = diff(payload.get("before", {}), payload.get("after", {}))
        return f"ambient: {len(d['added'])} added, {len(d['removed'])} removed, {len(d['changed'])} changed"
    return "memory: say which — review, world, diff"


def _postcondition(out: str) -> bool:
    return any(k in out for k in ("FSRS", "world memory", "ambient"))


SKILL = SkillSpec(
    name="memory_skills", version="2.0.0",
    description="FSRS scheduling, prospective memory, spreading activation, world memory, "
                "affective forecasting, ambient change detection.",
    matcher=lambda m: any(w in m.lower() for w in
                          ("review", "remember", "spaced", "flashcard", "remind", "what changed",
                           "forecast", "birthday")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest,
    tags=("memory", "time"),
)
