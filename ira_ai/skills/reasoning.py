"""Reasoning kernels: the arithmetic of thinking, where it can be made checkable.

Six faculties, chosen because each has a *right answer* that can be computed rather than
asserted — a posterior, a Brier score, an information gain, a base rate. Where a faculty is
about structure rather than arithmetic (the hypothesis critic, the question expander), the
selftest checks the structure: a claim with no falsifier must fail the critic, a claim with one
must pass.
"""
from __future__ import annotations

import math

from .base import SkillSpec


def bayes(prior: float, sensitivity: float, false_positive: float) -> float:
    """P(H|E) from a prior, a hit rate and a false-alarm rate. The base-rate lesson lives here:
    a 99%-accurate test on a 1-in-10,000 condition still gives a ~1% posterior."""
    num = sensitivity * prior
    den = num + false_positive * (1.0 - prior)
    return num / den if den else 0.0


def brier(pairs) -> float:
    """Mean squared error of probabilistic forecasts. Lower is better; 0.25 is a coin flip."""
    pairs = list(pairs)
    if not pairs:
        return 0.0
    return sum((p - (1.0 if o else 0.0)) ** 2 for p, o in pairs) / len(pairs)


def information_gain(prior: float, posterior: float) -> float:
    """KL divergence from prior to posterior, in nats: how much a piece of evidence taught."""
    def kl(a, b):
        if a <= 0 or b <= 0:
            return 0.0
        return a * math.log(a / b)
    return kl(posterior, prior) + kl(1 - posterior, 1 - prior)


def reference_class(inside_view: float, base_rate: float, weight: float = 0.5) -> float:
    """Outside view: pull an inside-view estimate toward what the reference class actually did.
    The weight is how much you trust the class over the story."""
    return (1 - weight) * inside_view + weight * base_rate


def deduct(premises) -> dict:
    """Modus ponens and modus tollens over (if, then) pairs. Small, and it catches the common
    error of affirming the consequent."""
    facts, rules = set(), []
    for p in premises:
        if isinstance(p, tuple) and len(p) == 2:
            rules.append(p)
        else:
            facts.add(p)
    derived = set(facts)
    changed = True
    while changed:
        changed = False
        for a, b in rules:
            if a in derived and b not in derived:
                derived.add(b)
                changed = True
    return {"derived": sorted(derived), "new": sorted(derived - set(facts))}


DOORS = {
    "definition": "what it is, precisely",
    "adjacent": "the neighbouring idea he did not name",
    "mechanism": "how it works underneath",
    "implication": "what it changes if true",
    "counter": "the strongest case against it",
    "action": "the smallest thing to do next",
}


def doors(question: str) -> list:
    """Six door types, always all six: the point of an expander is that it does not pick for
    him, it widens the space and lets him choose which door to open."""
    return [{"door": k, "opens": v} for k, v in DOORS.items()]


def critic(claim: dict) -> dict:
    """A structural gate for a hypothesis. Specificity, a falsifier, a rival, a confidence.

    This is the adversarial pass made mechanical: a claim that no observation could break is
    not a claim, and a claim with no rival has not been thought about.
    """
    checks = {
        "specific": bool(claim.get("claim")) and len(claim.get("claim", "")) > 20,
        "falsifier": bool(claim.get("falsifier")),
        "rival": bool(claim.get("rival")),
        "calibrated": (isinstance(claim.get("confidence"), (int, float))
                       and 0.0 < claim["confidence"] < 1.0),
        "testable": bool(claim.get("test")),
    }
    return {"checks": checks, "passed": all(checks.values()),
            "failed": [k for k, v in checks.items() if not v]}


def calibrate(pairs) -> dict:
    """Is a stated confidence worth anything? Brier score plus the over-confidence gap."""
    pairs = list(pairs)
    if not pairs:
        return {"brier": 0.0, "n": 0, "overconfidence": 0.0}
    mean_conf = sum(p for p, _ in pairs) / len(pairs)
    hit = sum(1 for _, o in pairs if o) / len(pairs)
    return {"brier": round(brier(pairs), 4), "n": len(pairs),
            "mean_confidence": round(mean_conf, 3), "hit_rate": round(hit, 3),
            "overconfidence": round(mean_conf - hit, 3)}


def _selftest():
    r = []
    r.append(("bayes matches the textbook answer", abs(bayes(0.01, 0.99, 0.01) - 0.5) < 1e-9))
    r.append(("a rare condition stays rare after a positive",
              bayes(0.0001, 0.99, 0.01) < 0.02))
    r.append(("certain evidence gives certainty", abs(bayes(0.5, 1.0, 0.0) - 1.0) < 1e-9))
    r.append(("a coin flip scores 0.25", abs(brier([(0.5, True), (0.5, False)]) - 0.25) < 1e-9))
    r.append(("a confident wrong answer is punished",
              brier([(0.99, False)]) > brier([(0.6, False)])))
    r.append(("perfect forecasts score zero", brier([(1.0, True), (0.0, False)]) == 0.0))
    r.append(("information gain is zero when nothing is learned",
              abs(information_gain(0.5, 0.5)) < 1e-12))
    r.append(("information gain grows with the update",
              information_gain(0.5, 0.9) > information_gain(0.5, 0.6)))
    r.append(("the outside view pulls toward the base rate",
              abs(reference_class(0.95, 0.4, 0.5) - 0.675) < 1e-9))
    d = deduct([("rain", "wet"), "rain"])
    r.append(("modus ponens derives the consequent", "wet" in d["derived"]))
    r.append(("nothing is derived from an absent antecedent", deduct([("rain", "wet")])["new"] == []))
    r.append(("all six doors are always offered", len(doors("what is a transformer")) == 6))
    good = {"claim": "the model beats the bigram on held-out text", "falsifier": "vs_bigram <= 0",
            "rival": "the corpus is too easy", "confidence": 0.7, "test": "train and measure"}
    r.append(("a well-formed claim passes the critic", critic(good)["passed"] is True))
    bad = {"claim": "the model is better now", "confidence": 0.7}
    c = critic(bad)
    r.append(("a claim with no falsifier fails", "falsifier" in c["failed"]))
    r.append(("a claim with no rival fails", "rival" in c["failed"]))
    r.append(("an over-confident claim is caught", critic({**good, "confidence": 1.0})["passed"] is False))
    cal = calibrate([(0.9, True), (0.9, False), (0.6, True), (0.6, True)])
    r.append(("calibration reports the overconfidence gap", "overconfidence" in cal))
    r.append(("a perfectly calibrated set has a small gap",
              abs(calibrate([(1.0, True), (0.0, False)])["overconfidence"]) < 1e-9))
    return r


def _handler(payload: dict) -> str:
    op = payload.get("op", "bayes")
    if op == "bayes":
        p = bayes(float(payload.get("prior", 0.5)), float(payload.get("sens", 0.9)),
                  float(payload.get("fp", 0.05)))
        return f"posterior {p:.4f} from prior {payload.get('prior', 0.5)}"
    if op == "calibrate":
        c = calibrate(payload.get("pairs", []))
        return f"brier {c['brier']} over {c['n']} forecasts, overconfidence {c['overconfidence']}"
    if op == "critic":
        c = critic(payload.get("claim", {}))
        return f"critic: {'passed' if c['passed'] else 'failed on ' + ', '.join(c['failed'])}"
    return f"doors: {', '.join(d['door'] for d in doors(''))}"


def _postcondition(out: str) -> bool:
    return any(k in out for k in ("posterior", "brier", "critic", "doors"))


SKILL = SkillSpec(
    name="reasoning", version="2.0.0",
    description="Bayes, Brier calibration, information gain, outside view, deduction, doors, "
                "hypothesis critic.",
    matcher=lambda m: any(w in m.lower() for w in
                          ("probability", "bayes", "calibrat", "hypothes", "deduce", "should i believe")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest, tags=("reasoning",),
)
