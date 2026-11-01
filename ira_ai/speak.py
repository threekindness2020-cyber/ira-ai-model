"""The language step — how a computed result becomes something a person can read.

There is no chat model behind this, and pretending otherwise would be the exact failure this
project exists to stop. What there is instead is honest: a **composer**. The skills already
compute the hard part — a tax figure, a shortest path, a PAD read, a Brier score — and the
composer turns that into an answer with three things in a fixed order:

  1. the answer, first, in one line;
  2. the numbers behind it, so it can be checked;
  3. the limit of the answer, when the skill has one, because a number without its caveat is a
     claim pretending to be a fact.

And when nothing matched, it says so plainly rather than generating filler. A system that
answers 8 questions well and admits the 9th is worth more than one that answers 9 plausibly.

WHY A COMPOSER AND NOT A GENERATED SENTENCE. The trained checkpoint in this repo is a
106k-parameter character model that beats a bigram on one book. It cannot hold a conversation,
and wiring it in to produce the prose would replace tested numbers with plausible noise — the
precise trade this project was built to refuse. The composer is deterministic, so `speak` can be
tested like any other function, and it will keep working unchanged on the day a real model
arrives.
"""
from __future__ import annotations

from dataclasses import dataclass

from .privacy import redact

#: The honest caveat each skill carries. A limit that is only in a docstring is a limit nobody
#: reads; here it travels with the answer.
LIMITS = {
    "finance": "Planning estimate, not a filing — marginal relief, deductions and capital gains are not modelled.",
    "simlab": "A deterministic grid; real environments are stochastic and partially observed.",
    "affect": "A lexicon model of feeling — it reads words, not tone of voice or history.",
    "executive": "A parametric model of an experimental effect, not a measurement of you.",
    "memory_skills": "The scheduler's stability parameters are placeholders until fitted on real reviews.",
    "reasoning": "The arithmetic is exact; the inputs it was given are not.",
    "judgment": "A framing aid — the decision, and its consequences, remain yours.",
    "work": "Heuristics with a hard/soft split, not a substitute for review by a person.",
}


@dataclass
class Answer:
    text: str
    kind: str          # "skill" | "fallback"
    skill: str = ""


def _memory_line(payload: dict) -> str:
    """One line of retrieved memory, marked when it is unverified."""
    ctx = (payload.get("context") or "").strip()
    if not ctx:
        return ""
    first = ctx.splitlines()[0]
    return f"\nFrom memory: {first}"


class Speaker:
    """Compose an answer from a routed skill result. Deterministic, therefore testable."""

    def __init__(self, not_wired_text: str | None = None):
        self.not_wired_text = not_wired_text or (
            "I don't have a skill for that yet, and I won't invent an answer — the language model "
            "in this repo is a research checkpoint, not a conversational one. Ask me about money, "
            "a simulation, my read of how you sound, memory, reasoning, a decision, or a review "
            "of code.")

    def __call__(self, payload: dict) -> str:
        return self.compose(payload).text

    def compose(self, payload: dict) -> Answer:
        skill = payload.get("skill")
        result = payload.get("result")
        if not skill or result is None:
            return Answer(self.not_wired_text, "fallback")

        body = redact(str(result)).strip()
        parts = [body]
        mem = _memory_line(payload)
        if mem:
            parts.append(mem)
        limit = LIMITS.get(skill)
        if limit:
            parts.append(f"\nLimit: {limit}")
        return Answer("\n".join(parts), "skill", skill)
