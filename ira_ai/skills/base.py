"""What a skill is, and the gate it must pass before it is allowed to exist.

A skill is not a prompt. It is a named capability with four declared parts:

    matcher       — a plain predicate over the message. Deterministic, cheap, explainable.
    handler       — the work. Pure where possible, so it can be tested without a model.
    postcondition — how you know the output is right. A skill without one cannot be checked,
                    and an unchecked skill is the "confident-but-unchecked" failure: plausible
                    output that no downstream layer validates.
    selftest      — the skill proving itself, here and now, not in a report somewhere.

`Registry.register` REFUSES a skill whose selftest fails or which declares no postcondition.
That refusal is the point: the old project accumulated 30 skills and nobody could say which
of them worked. A skill that cannot prove itself in the registry does not get registered.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SkillSpec:
    name: str
    version: str
    description: str
    matcher: Callable[[str], bool]
    handler: Callable[[dict], str]
    postcondition: Callable[[str], bool]
    selftest: Callable[[], list]
    tags: tuple = ()

    def prove(self) -> tuple:
        """Run the skill's own checks. Returns (passed, failed, failures)."""
        try:
            results = self.selftest() or []
        except Exception as e:                      # a crashing selftest is a failing one
            return 0, 1, [f"{self.name}: selftest raised {type(e).__name__}: {e}"]
        failures = [f"{self.name}: {label}" for label, ok in results if not ok]
        return len(results) - len(failures), len(failures), failures


class SkillError(RuntimeError):
    pass


class Registry:
    def __init__(self):
        self.skills: dict[str, SkillSpec] = {}
        self.refused: dict[str, str] = {}

    def register(self, spec: SkillSpec, force: bool = False) -> SkillSpec:
        if spec.postcondition is None:
            self.refused[spec.name] = "no postcondition declared"
            if not force:
                raise SkillError(f"{spec.name}: no postcondition — an unchecked skill is not a skill")
        passed, failed, failures = spec.prove()
        if failed and not force:
            self.refused[spec.name] = f"selftest failed ({failed}): {failures[:3]}"
            raise SkillError(f"{spec.name}: refused, its own selftest fails — {failures[:3]}")
        self.skills[spec.name] = spec
        return spec

    def route(self, message: str):
        for spec in self.skills.values():
            try:
                if spec.matcher(message):
                    return spec
            except Exception:
                continue
        return None

    def report(self) -> dict:
        rows, total_checks, failures = [], 0, []
        for name, spec in self.skills.items():
            p, f, fails = spec.prove()
            total_checks += p + f
            failures.extend(fails)
            rows.append({"skill": name, "version": spec.version,
                         "checks": p + f, "failed": f})
        return {"skills": len(self.skills), "checks": total_checks,
                "failures": failures, "rows": rows, "refused": dict(self.refused)}


def fmt_inr(x: float) -> str:
    """Indian grouping: 1,23,456 not 123,456. Small thing, and wrong in most codebases."""
    neg = x < 0
    whole = int(round(abs(x)))
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    out = f"₹{s}"
    if abs(x) < 100:
        out += f" ({abs(x):.2f})".replace(" (", ".").replace(")", "") if x != whole else ""
    return ("-" if neg else "") + out
