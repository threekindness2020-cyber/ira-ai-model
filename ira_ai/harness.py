"""The turn loop — the agent, as distinct from the model.

Four rules from the harness literature, each of which shows up as code here:

1. **The least agentic thing that works, first.** A skill is a plain predicate over the
   message. It is checked before any model judgement is spent. Model output is a *proposal*
   until a deterministic layer accepts it.
2. **Context is selected, not accumulated.** `context.build` decides what the turn sees.
3. **Memory is untrusted until re-verified.** Stale items arrive labelled, not silently.
4. **Everything is traced, redacted at write time.** A turn that cannot be reconstructed is a
   turn that cannot be reviewed — and the trace is where a mistake becomes visible.

What this loop does NOT do yet: speak. There is no chat-capable model behind it, and pretending
otherwise would be the exact failure this project exists to stop. `speak` is a parameter, the
default says plainly that it is not wired, and the routing and context layers are testable
without it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import context as ctx_mod
from .memory import Memory
from .privacy import safe_for_log
from .speak import Speaker


@dataclass
class Skill:
    name: str
    matcher: object                 # callable(text) -> bool
    handler: object                 # callable(turn_input) -> str
    postcondition: object = None    # callable(result) -> bool ; None means "no check declared"

    def check(self, result: str) -> bool:
        return True if self.postcondition is None else bool(self.postcondition(result))


@dataclass
class Turn:
    message: str
    context: object = None
    skill: str | None = None
    answer: str = ""
    trace: dict = field(default_factory=dict)


def not_wired(turn_input) -> str:
    return Speaker()({})


def _ok(skill, result) -> bool:
    """Works for both a harness.Skill and a skills.base.SkillSpec, so the two stay decoupled."""
    pc = getattr(skill, "postcondition", None)
    if pc is None:
        return True
    try:
        return bool(pc(result))
    except Exception:
        return False


class Harness:
    def __init__(self, memory: Memory | None = None, skills=None, speak=None,
                 budget_tokens: int = 600, clock=time.time, generate=None, registry=None):
        self.memory = memory or Memory()
        if registry is not None and skills is None:
            skills = list(registry.skills.values())
        self.skills: list = list(skills or [])
        # `speak` composes the answer; `generate` would be a language model, and is None on
        # purpose. They are separate so that "a model produced this" is always distinguishable
        # from "a computation was written up".
        self.speak = speak or Speaker()
        self.generate = generate
        self.budget_tokens = budget_tokens
        self.clock = clock
        self.turns: list[Turn] = []

    def add_skill(self, skill: Skill) -> "Harness":
        self.skills.append(skill)
        return self

    def route(self, message: str):
        """Deterministic first. The first skill whose predicate fires wins, and the reason is
        recorded — a router you cannot explain is a router you cannot debug."""
        for s in self.skills:
            try:
                if s.matcher(message):
                    return s, f"matched {s.name}"
            except Exception as e:                      # a broken predicate must not kill a turn
                return None, f"{s.name} raised {type(e).__name__}"
        return None, "no skill matched"

    def turn(self, message: str) -> Turn:
        now = self.clock()
        retrieved = self.memory.retrieve(message, now=now)
        ctx = ctx_mod.build(retrieved, budget_tokens=self.budget_tokens)
        skill, why = self.route(message)

        t = Turn(message=message, context=ctx)
        payload = {"message": message, "context": ctx.as_text(), "route": why}
        result = None
        if skill is not None:
            try:
                result = skill.handler(payload)
                ok = _ok(skill, result)
                if not ok:
                    t.trace["postcondition"] = "FAILED — output is a proposal, not a result"
                    result = None          # a failed postcondition is not an answer
            except Exception as e:
                t.trace["handler_error"] = f"{type(e).__name__}: {e}"
                result = None
        payload["skill"] = skill.name if (skill is not None and result is not None) else None
        payload["result"] = result
        t.skill = payload["skill"]
        t.answer = self.speak(payload)
        t.trace["composed_by"] = "skill" if result is not None else "fallback"
        if self.generate is not None:
            t.trace["generated"] = True

        t.trace.update({
            "route": why,
            "context_items": len(ctx.items),
            "context_tokens": ctx.used_tokens,
            "context_notes": list(ctx.notes),
            "sources": [i.source for i in ctx.items],
            "at": now,
        })
        self.turns.append(t)
        return t

    def trace(self) -> list[dict]:
        """The reviewable record. Redacted at write time, never after the fact."""
        return [safe_for_log({"message": t.message, "skill": t.skill,
                              "answer": t.answer, **t.trace}) for t in self.turns]
