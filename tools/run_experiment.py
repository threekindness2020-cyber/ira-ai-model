#!/usr/bin/env python3
"""Run a sealed experiment and write the result — the thing CI calls.

    python3 tools/run_experiment.py --out experiments/2026-11-01.json
    python3 tools/run_experiment.py --reps 40 --json

Design notes that matter more than the code:

* The protocol is **sealed before the run** (expected outcome + falsifier written first). If either
  is missing the run refuses — an experiment whose success criteria can move afterwards is not one.
* The seed is fixed and recorded, so a rerun on a different machine gives the same numbers.
* The Monte Carlo error is printed beside every mean. A rate without its uncertainty is a number
  nobody can act on.
* Nothing here touches the network, so it is safe to run on a CI runner.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.experiment import Protocol, evaluate, gridworld_compare, report, run
from ira_ai.skills.simlab import Grid

#: Two maps on purpose: a single grid can make a policy look good by luck of the layout.
MAPS = {
    "open": ["S....", ".##..", "..#..", "..##.", "....G"],
    # a serpentine corridor: solvable, but long enough that a wandering policy almost never stumbles
    # onto the goal. The first corridor map I wrote was UNSOLVABLE, and the experiment honestly said
    # "inconclusive" with both policies at zero — a correct answer to a useless question.
    "corridor": ["S...#", ".#..#", ".#...", ".####", "....G"],
}


def build(map_name: str = "open", reps: int = 20, seed: int = 1) -> Protocol:
    return Protocol(
        aims=f"does a learned policy beat random search on the '{map_name}' grid",
        dgm=f"deterministic grid '{map_name}'; the seed varies only the exploration order",
        estimand="reach-goal rate",
        methods=["greedy_q", "random"],
        measure="success_rate",
        n_reps=reps,
        seed=seed,
        threshold=0.2,
        expected_if_true="greedy_q reaches the goal in nearly every run; random reaches it rarely",
        falsifier="greedy_q's rate is within Monte Carlo noise of random's",
    ).freeze()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="open", choices=sorted(MAPS))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", action="store_true", help="print the result as JSON only")
    a = ap.parse_args(argv)

    proto = build(a.map, a.reps, a.seed)
    sims = gridworld_compare(lambda seed: Grid(MAPS[a.map]))
    result = run(proto, sims)
    evaluate(result)

    payload = {
        "map": a.map, "reps": a.reps, "seed": a.seed,
        # The environment is part of the result, not decoration: a number produced on an unknown
        # OS is a number you cannot reproduce. GitHub sets ImageOS and ImageVersion on its runners;
        # both are recorded when present, and their absence is recorded honestly as null.
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "runner_os": os.environ.get("RUNNER_OS"),
            "image_os": os.environ.get("ImageOS"),
            "image_version": os.environ.get("ImageVersion"),
        },
        "protocol": proto.ademp(),
        "means": result.means, "mcse": result.mcse,
        "effect": result.effect, "verdict": result.verdict,
    }
    if a.json:
        print(json.dumps(payload, indent=2))
    else:
        print(report(result))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
