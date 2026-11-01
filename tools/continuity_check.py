#!/usr/bin/env python3
"""Continuity across a PROCESS BOUNDARY — the claim unit tests can only approximate.

    python3 tools/continuity_check.py write --dir /tmp/session
    python3 tools/continuity_check.py read  --dir /tmp/session
    python3 tools/continuity_check.py repertoire

`test_persona.py` proves save-then-load works inside one interpreter. That is not the claim she
makes. The claim is *"she remembers tomorrow"* — which means the state has to survive the process
that wrote it being gone. So `write` and `read` are separate invocations, and CI runs them as
separate steps. If the two ever disagree, the state did not survive; it was still in memory.

`repertoire` is the other half: 33 emotional states, each of which must render, and none of which
may sound romantic. Those are contracts, so they are checked rather than assumed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.agent import Agent
from ira_ai.emotions import ALL, COMPANION, REPERTOIRE, profile
from ira_ai.episodes import Episodes
from ira_ai.mood import Mood
from ira_ai.persona import ROMANCE, Voice
from ira_ai.world import World

TURNS = [
    "my name is Aryan and I am building ira-ai-model",
    "I am devastated, the launch failed",
    "I fixed the packing cache today",
]


def _snap(mood) -> dict:
    """Mood is a plain dataclass — read the fields, do not invent a method that is not there."""
    return {"pleasure": round(mood.pleasure, 4), "arousal": round(mood.arousal, 4),
            "dominance": round(mood.dominance, 4), "grievance": round(mood.grievance, 4)}


def _paths(d):
    return (os.path.join(d, "mood.json"), os.path.join(d, "world.json"),
            os.path.join(d, "episodes.json"))


def phase_write(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    mood_p, world_p, ep_p = _paths(d)
    mood = Mood.load(mood_p)
    world = World(world_p)
    episodes = Episodes(ep_p)
    agent = Agent(mood=mood, world=world, episodes=episodes)
    for t in TURNS:
        agent.answer(t)
    agent.end_session()
    mood.save(mood_p)
    world.save()
    episodes.save()
    state = {"mood": _snap(mood), "world": world.brief(), "episodes": len(episodes.recent(365))}
    print(json.dumps(state, indent=2))
    print(f"\nwrote {d}")
    return 0


def phase_read(d: str) -> int:
    mood_p, world_p, ep_p = _paths(d)
    for p in (mood_p, world_p, ep_p):
        if not os.path.exists(p):
            print(f"MISSING {p} — the writing process left nothing behind", file=sys.stderr)
            return 1
    mood = Mood.load(mood_p)
    world = World(world_p).load()
    episodes = Episodes(ep_p).load()
    snap = _snap(mood)
    brief = world.brief()
    eps = episodes.recent(365)

    problems = []
    if "Aryan" not in brief:
        problems.append(f"his name did not survive the process boundary: {brief!r}")
    if snap["pleasure"] >= 0.0:
        problems.append(f"mood did not carry the sad turn: pleasure {snap['pleasure']}")
    if not eps:
        problems.append("no episode survived")

    print(json.dumps({"mood": snap, "world": brief, "episodes": len(eps)}, indent=2))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print("\ncontinuity survived a process boundary: name, mood and episode all present")
    return 0


def phase_repertoire() -> int:
    voice = Voice()
    problems, rendered = [], set()
    for name in ALL:            # 24 Plutchik + 9 companion = 33
        e = ALL[name]
        out = voice.shape("The build passed.", expression=profile(e), hour=12)
        if not out or not out.strip():
            problems.append(f"{name}: rendered nothing")
        rendered.add(out)
        low = out.lower()
        for bad in ROMANCE:
            if bad in low:
                problems.append(f"{name}: sounds romantic ({bad!r})")
    if len(rendered) < 12:
        problems.append(f"only {len(rendered)} distinct renderings across {len(ALL)} states")
    print(f"states: {len(ALL)} ({len(REPERTOIRE)} Plutchik + {len(COMPANION)} companion) "
          f"| distinct renderings: {len(rendered)}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print("the whole repertoire renders, and none of it sounds romantic")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["write", "read", "repertoire"])
    ap.add_argument("--dir", default="/tmp/ira-session")
    a = ap.parse_args(argv)
    if a.phase == "write":
        return phase_write(a.dir)
    if a.phase == "read":
        return phase_read(a.dir)
    return phase_repertoire()


if __name__ == "__main__":
    raise SystemExit(main())
