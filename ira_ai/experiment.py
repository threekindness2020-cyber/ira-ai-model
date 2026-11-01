"""Designing and running an experiment — with the protocol written down BEFORE the result is seen.

The failure this is built against is the ordinary human one: run something, look at what came out, and
then decide what it was supposed to show. Every choice here exists to make that impossible.

**ADEMP**, the planning and reporting structure used for simulation studies in the methodological
literature, is the spine:

    Aims                     what the study is for
    Data-generating mechanism how the runs are produced
    Estimands and targets    what is being measured
    Methods                  what is being compared
    Performance measures     how the comparison is judged

and the one thing added on top, which matters more than any of it: **the expected outcome and the
falsifier are recorded in the protocol before the first run.** `Protocol.frozen` is set when it is
sealed; `run()` refuses a protocol that was not frozen, and `evaluate()` can only compare against what
was written down.

Two smaller disciplines from the same literature, both cheap and both here: a **fixed seed**, and a
**Monte Carlo standard error** reported beside every estimate — a number without its uncertainty is a
number you cannot act on. The repetition count is chosen to reach a target MCSE rather than picked
because it looked like enough.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Protocol:
    aims: str
    dgm: str                                   # data-generating mechanism
    estimand: str
    methods: list = field(default_factory=list)
    measure: str = "success_rate"
    n_reps: int = 20
    seed: int = 0
    expected_if_true: str = ""                 # written BEFORE running
    falsifier: str = ""                        # what would show it is wrong
    threshold: float = 0.0                     # the difference that counts as an effect
    frozen: bool = False
    sealed_at: float = 0.0

    def freeze(self) -> "Protocol":
        if not self.expected_if_true or not self.falsifier:
            raise ValueError("a protocol without an expected outcome and a falsifier is not a protocol")
        self.frozen = True
        self.sealed_at = time.time()
        return self

    def ademp(self) -> dict:
        return {"aims": self.aims, "data_generating_mechanism": self.dgm,
                "estimand": self.estimand, "methods": self.methods,
                "performance_measure": self.measure, "n_reps": self.n_reps, "seed": self.seed,
                "expected_if_true": self.expected_if_true, "falsifier": self.falsifier,
                "threshold": self.threshold, "frozen": self.frozen}


@dataclass
class Result:
    protocol: Protocol
    raw: dict = field(default_factory=dict)         # method -> list of per-rep values
    means: dict = field(default_factory=dict)
    mcse: dict = field(default_factory=dict)
    verdict: str = ""
    effect: float = 0.0
    notes: str = ""


def mcse_rate(values: list, z: float = 1.96) -> float:
    """Half-width of a Wilson interval — not sqrt(p(1-p)/n).

    The textbook Monte Carlo error of a rate collapses to ZERO when every run succeeded or every run
    failed, which reports perfect certainty from twenty observations. Wilson stays non-zero at the
    boundaries, and the first experiment this module ran hit exactly that case (20/20 and 0/20).
    """
    n = len(values)
    if n < 2:
        return float("nan")
    p = sum(values) / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return half


def mcse_mean(values: list) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return math.sqrt(var / n)


def reps_for(target_mcse: float = 0.05, p: float = 0.5) -> int:
    """How many repetitions to reach a target Monte Carlo error. Chosen, not guessed."""
    return max(2, math.ceil(p * (1 - p) / (target_mcse ** 2)))


def run(protocol: Protocol, simulators: dict, *, reps: int | None = None) -> Result:
    """Execute a FROZEN protocol. A protocol that was not sealed cannot be run.

    Sealing is the whole point: an unfrozen protocol can be edited after the numbers appear, and an
    experiment whose success criteria move is not an experiment.
    """
    if not protocol.frozen:
        raise RuntimeError("protocol not frozen — write the expected outcome and the falsifier first")
    n = reps or protocol.n_reps
    res = Result(protocol=protocol)
    for name in protocol.methods:
        sim = simulators.get(name)
        if sim is None:
            res.notes += f"no simulator for {name}; "
            continue
        vals = []
        for i in range(n):
            vals.append(float(sim(seed=protocol.seed * 1000 + i)))
        res.raw[name] = vals
        res.means[name] = round(sum(vals) / len(vals), 4)
        res.mcse[name] = round(mcse_rate(vals) if protocol.measure.endswith("rate") else mcse_mean(vals), 4)
    return res


def evaluate(result: Result) -> Result:
    """Compare the outcome against what the protocol said BEFORE, not against what looks good now."""
    p = result.protocol
    names = [m for m in p.methods if m in result.means]
    if len(names) < 2:
        result.verdict = "inconclusive: fewer than two methods produced results"
        return result
    a, b = names[0], names[1]
    effect = result.means[a] - result.means[b]
    result.effect = round(effect, 4)
    # the difference must clear BOTH the pre-declared threshold and the Monte Carlo noise
    noise = (result.mcse.get(a, 0) or 0) + (result.mcse.get(b, 0) or 0)
    if abs(effect) < max(p.threshold, noise):
        result.verdict = (f"inconclusive: effect {effect:+.3f} is inside the noise "
                          f"(mcse sum {noise:.3f}) or below the declared threshold {p.threshold}")
    elif effect > 0:
        result.verdict = f"confirmed: {a} beats {b} by {effect:+.3f} (noise {noise:.3f})"
    else:
        result.verdict = f"falsified: {a} is worse than {b} by {effect:+.3f} (noise {noise:.3f})"
    return result


def report(result: Result) -> str:
    p = result.protocol
    lines = [f"Aims: {p.aims}", f"Mechanism: {p.dgm}", f"Estimand: {p.estimand}",
             f"Measure: {p.measure} over {p.n_reps} reps, seed {p.seed}",
             f"Expected if true: {p.expected_if_true}", f"Falsifier: {p.falsifier}", ""]
    for m in p.methods:
        if m in result.means:
            lines.append(f"  {m:<14} {result.means[m]:.4f}  ±{result.mcse[m]:.4f} (MCSE)")
    lines.append("")
    lines.append(f"Verdict: {result.verdict}")
    if result.notes:
        lines.append(f"Notes: {result.notes}")
    return "\n".join(lines)


# --- a ready-made experiment on the gridworld -------------------------------------
def gridworld_compare(grid_factory: Callable[[int], object]) -> tuple:
    """A concrete, reproducible experiment: does model-free learning beat random search?

    Both methods face the identical grid and seed, so the only difference is the policy.
    """
    from .skills.simlab import q_learning, roll

    def greedy(seed: int) -> float:
        g = grid_factory(seed)
        _Q, policy = q_learning(g, episodes=300, seed=seed)   # returns (Q, policy)
        steps = roll(g, policy)
        return 1.0 if steps is not None else 0.0

    def random_policy(seed: int) -> float:
        import random as _r
        g = grid_factory(seed)
        rng = _r.Random(seed)
        # a policy is a MAPPING from state to action, not a callable — `roll` indexes it
        pol = {st: rng.choice(["up", "down", "left", "right"]) for st in g.states() if st != g.goal}
        steps = roll(g, pol, limit=200)
        return 1.0 if steps is not None else 0.0

    return {"greedy_q": greedy, "random": random_policy}
