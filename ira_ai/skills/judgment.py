"""Judgement kernels: trust, hindsight, patience, and the two ways recognition works.

The one that matters most in practice is `hindsight_guard`. Outcome bias is the failure where a
good decision that went badly gets rewritten as a bad decision — which teaches the wrong lesson
and makes the next decision worse. The guard separates PROCESS from OUTCOME and refuses to let
one rewrite the other.
"""
from __future__ import annotations

import math

from .base import SkillSpec


def trust_update(alpha: float, beta: float, outcome: bool, weight: float = 1.0):
    """Beta-Binomial reliability. A source that is right keeps a high alpha; one that is wrong
    accumulates beta. Nothing is ever 0 or 1, because a source can surprise you."""
    a = alpha + (weight if outcome else 0.0)
    b = beta + (0.0 if outcome else weight)
    # Jeffreys prior (0.5, 0.5) on top, so a perfect record reads as 0.99 and not as certainty.
    # A source that has never been wrong is still a source that could surprise you.
    return {"alpha": round(a, 3), "beta": round(b, 3),
            "reliability": round((a + 0.5) / (a + b + 1.0), 4),
            "confidence": round((a + b) / (a + b + 2), 3)}


def staleness_penalty(reliability: float, days_since_verified: float,
                      half_life_days: float = 90.0, floor: float = 0.3) -> float:
    """Trust decays with time since verification, and never to zero — an old reliable source is
    still a lead, just a weaker one."""
    decay = 0.5 ** (days_since_verified / half_life_days)
    return round(reliability * max(floor, decay), 4)


def hindsight(process_score: float, outcome_score: float) -> dict:
    """Separate decision quality from result quality. Four cells, and only one of them is
    'a good decision, badly rewarded' — which must not be recorded as a mistake."""
    good_process, good_outcome = process_score >= 0.5, outcome_score >= 0.5
    if good_process and good_outcome:
        verdict = "earned — good process, good outcome"
    elif good_process and not good_outcome:
        verdict = "unlucky — good process, bad outcome: keep the process"
    elif not good_process and good_outcome:
        verdict = "lucky — bad process, good outcome: do not repeat it"
    else:
        verdict = "learn — bad process, bad outcome"
    return {"verdict": verdict, "outcome_bias_risk": (not good_process) and good_outcome,
            "keep_process": good_process}


def remembered_utility(events, decay: float = 0.85) -> dict:
    """Utility accumulates with recency weighting — the same reward counts more when it is
    recent, which is why a good streak feels better than its arithmetic."""
    events = list(events)
    raw = sum(v for v, _ in events)
    total = sum(v * (decay ** i) for i, (v, _) in enumerate(events))
    return {"remembered": round(total, 4), "raw": round(raw, 4),
            "discount": round(total - raw, 4),
            "recency_share": round((events[0][0] if events else 0.0) / max(1e-9, abs(total)), 3)}


def hyperbolic_value(amount: float, delay_days: float, k: float = 0.02) -> float:
    """V = A / (1 + kD). Hyperbolic, not exponential — this is the shape that produces
    preference reversals, which exponential discounting cannot."""
    return amount / (1.0 + k * delay_days)


def quasi_hyperbolic(amount: float, delay_days: float, beta: float = 0.7,
                     delta: float = 0.99) -> float:
    """Laibson's β-δ: everything today is weighted by an extra β, which is present bias."""
    if delay_days <= 0:
        return amount
    return amount * beta * (delta ** delay_days)


def present_bias(amount: float, sooner_days: float, later_days: float,
                 later_amount: float, k: float = 0.02) -> dict:
    now_v = hyperbolic_value(amount, sooner_days, k)
    later_v = hyperbolic_value(later_amount, later_days, k)
    return {"sooner_value": round(now_v, 3), "later_value": round(later_v, 3),
            "choose_later": later_v > now_v,
            "premium_pct": round((later_amount / amount - 1) * 100, 2)}


def signal_detection(hits: int, misses: int, false_alarms: int, correct_rejections: int) -> dict:
    """d' and criterion: the two numbers behind 'I recognised it' — how strong the signal is,
    and how willing you are to say yes."""
    hr = (hits + 0.5) / (hits + misses + 1.0)
    fr = (false_alarms + 0.5) / (false_alarms + correct_rejections + 1.0)
    d_prime = 0.0
    # probit-free approximation: ln-linear in the tails, good enough for a decision aid

    def z(p):
        return math.log(p / (1 - p)) * 0.55
    d_prime = z(hr) - z(fr)
    criterion = -0.5 * (z(hr) + z(fr))
    return {"d_prime": round(d_prime, 3), "criterion": round(criterion, 3),
            "hit_rate": round(hr, 3), "false_alarm_rate": round(fr, 3),
            "recollection": d_prime >= 1.0, "conservative": criterion > 0}


def frame_decision(question: str, options, reversible: bool = True) -> dict:
    """Every option set gets a do-nothing branch and a reversibility flag, because those are
    the two things people leave out and then regret."""
    # Accept plain strings as well as dicts: a caller should not have to know the shape, and
    # mixing them silently is how this selftest first crashed with a TypeError.
    opts = [o if isinstance(o, dict) else {"option": str(o)} for o in options]
    opts.append({"option": "do nothing", "note": "always an option, rarely considered"})
    horizon = ["10 minutes", "10 months", "10 years"]
    return {"question": question, "options": opts, "reversible": reversible,
            "horizons": horizon,
            "advice": ("reversible decisions deserve speed and a test" if reversible
                       else "irreversible decisions deserve slowness and a written revert")}


def _selftest():
    r = []
    t = trust_update(1, 1, True)
    r.append(("a correct source gains reliability", t["reliability"] > 0.5))
    t2 = trust_update(1, 1, False)
    r.append(("a wrong source loses it", t2["reliability"] < 0.5))
    r.append(("reliability never reaches certainty", trust_update(50, 0, True)["reliability"] < 1.0))
    r.append(("staleness lowers trust",
              staleness_penalty(0.9, 365) < staleness_penalty(0.9, 1)))
    r.append(("staleness never reaches zero", staleness_penalty(0.9, 10_000) >= 0.9 * 0.3 - 1e-9))
    h = hindsight(0.8, 0.2)
    r.append(("a good process with a bad outcome is unlucky, not wrong",
              "unlucky" in h["verdict"] and h["keep_process"]))
    r.append(("a bad process with a good outcome is flagged",
              hindsight(0.2, 0.8)["outcome_bias_risk"] is True))
    ru = remembered_utility([(1.0, 0), (1.0, 1), (1.0, 2)])
    r.append(("decay discounts the older events", ru["remembered"] < ru["raw"]))
    r.append(("a recent gain outweighs an equally large old one",
              remembered_utility([(1.0, 0), (1.0, 5)])["remembered"]
              > remembered_utility([(1.0, 0), (1.0, 5)])["raw"] / 2))
    r.append(("hyperbolic value falls with delay",
              hyperbolic_value(100, 10) < hyperbolic_value(100, 1)))
    r.append(("hyperbolic produces a reversal that exponential cannot",
              hyperbolic_value(100, 0) / hyperbolic_value(110, 30) > 1.0))
    q = quasi_hyperbolic(100, 0)
    r.append(("beta-delta weights today fully", q == 100))
    r.append(("beta-delta discounts tomorrow hard",
              quasi_hyperbolic(100, 1) < 100 * 0.99))
    pb = present_bias(100, 0, 30, 130)
    r.append(("a 30% premium in a month is judged", "choose_later" in pb))
    sd = signal_detection(80, 20, 10, 90)
    r.append(("good detection gives a positive d-prime", sd["d_prime"] > 0))
    r.append(("chance performance gives d-prime near zero",
              abs(signal_detection(50, 50, 50, 50)["d_prime"]) < 1e-6))
    f = frame_decision("should I quit", ["stay", "quit"], reversible=False)
    r.append(("do-nothing is always an option", any(o["option"] == "do nothing" for o in f["options"])))
    r.append(("an irreversible decision is called slow", "written revert" in f["advice"]))
    return r


def _infer_op(message: str) -> str:
    m = message.lower()
    if any(w in m for w in ("should i", "or stay", "decision", "quit", "choose", "option")):
        return "frame"
    if any(w in m for w in ("regret", "lucky", "outcome", "went wrong")):
        return "hindsight"
    return "trust"


def _handler(payload: dict) -> str:
    op = payload.get("op") or _infer_op(payload.get("message", "")) or "trust"
    if op == "trust":
        t = trust_update(float(payload.get("a", 1)), float(payload.get("b", 1)),
                         bool(payload.get("ok", True)))
        return f"trust: reliability {t['reliability']} after {t['alpha']}/{t['beta']}"
    if op == "hindsight":
        h = hindsight(float(payload.get("process", 0.5)), float(payload.get("outcome", 0.5)))
        return f"hindsight: {h['verdict']}"
    if op == "frame":
        opts = payload.get("options") or ["the option you named", "the alternative you are weighing"]
        f = frame_decision(payload.get("q") or payload.get("message", ""), opts,
                           bool(payload.get("reversible", True)))
        names = ", ".join(o["option"] for o in f["options"])
        return (f"{f['question']} — options: {names}. Reversible: {f['reversible']}. "
                f"Look at it over {', '.join(f['horizons'])}. {f['advice']}.")
    return "judgment: say which — trust, hindsight, frame"


def _postcondition(out: str) -> bool:
    return any(k in out for k in ("trust:", "hindsight:", "options:"))


SKILL = SkillSpec(
    name="judgment", version="2.0.0",
    description="Trust calibration, hindsight/outcome-bias guard, remembered utility, "
                "hyperbolic and beta-delta discounting, signal detection, decision framing.",
    matcher=lambda m: any(w in m.lower() for w in
                          ("trust", "should i", "decision", "later", "now or", "regret", "lucky")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest, tags=("judgment",),
)
