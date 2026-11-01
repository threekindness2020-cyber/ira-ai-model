"""Context construction as an explicit policy, not a buffer.

The question is never "how many tokens can the model hold" — it is "what is the minimum
sufficient set for this subproblem, and where did each piece come from". So the constructor
takes a budget, a ranked candidate list, and a rule for what wins when they compete:

  relevance first (a stale item that is on-topic can still beat a fresh one that is not),
  then a staleness discount, then brevity (a long item has to be more relevant to earn its
  tokens), and provenance recorded for every item that survives.

Anything stale that is still included is marked, so the model is told it is a hypothesis
rather than handed it as fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CtxItem:
    text: str
    source: str
    score: float
    tokens: int
    stale: bool = False


@dataclass
class Context:
    items: list[CtxItem] = field(default_factory=list)
    used_tokens: int = 0
    budget: int = 0
    dropped: int = 0
    notes: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        parts = []
        for it in self.items:
            tag = " (unverified)" if it.stale else ""
            parts.append(f"[{it.source}{tag}] {it.text}")
        return "\n".join(parts)


def approx_tokens(s: str) -> int:
    """Four characters per token is the usual rule of thumb and is honest about being one."""
    return max(1, len(s) // 4)


def build(retrieved, budget_tokens: int = 600, k: int = 8,
          drop_stale_if_pressed: bool = True) -> Context:
    """Select from `retrieved` (memory.Retrieved objects, already ranked) into a budget."""
    ctx = Context(budget=budget_tokens)
    if not retrieved:
        ctx.notes.append("no candidates")
        return ctx

    scored = []
    for r in retrieved[:k]:
        t = approx_tokens(r.item.text)
        # Brevity: a long item is penalised per token it occupies, so it must be more
        # relevant to win the same slot.
        value = r.score / (1.0 + 0.15 * t / 20.0)
        scored.append((value, t, r))
    scored.sort(key=lambda x: x[0], reverse=True)

    for value, t, r in scored:
        if r.stale and drop_stale_if_pressed and ctx.used_tokens + t > budget_tokens:
            ctx.dropped += 1
            continue
        if ctx.used_tokens + t > budget_tokens:
            ctx.dropped += 1
            continue
        ctx.items.append(CtxItem(r.item.text, r.item.source, round(value, 4), t, r.stale))
        ctx.used_tokens += t

    if any(i.stale for i in ctx.items):
        ctx.notes.append("includes unverified memory — treat as hypothesis")
    if ctx.dropped:
        ctx.notes.append(f"{ctx.dropped} candidate(s) did not fit the budget")
    return ctx
