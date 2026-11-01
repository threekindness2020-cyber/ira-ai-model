"""Deciding when to grow — parameters as a consequence of data, not of ambition.

The rule that makes this a decision rather than a wish comes from the scaling literature: a
compute-optimal model reads about **twenty tokens per parameter**, and both grow as the square root of
compute — `D_opt ≈ 20·N_opt`, `N_opt ≈ sqrt(C/120)` with `C = 6ND`. The ratio is flat rather than
sharp (being 1.5x off costs roughly 6% of compute), which is exactly why it is useful as a *guide*
and useless as a target to hit precisely.

Applied honestly to this repo, the rule says something uncomfortable and worth hearing: **a bigger
model is not justified by wanting one.** It is justified when the corpus has grown enough to feed it.
At 21,456 instruction pairs (~1.2 M tokens) the data supports roughly 60 K parameters — which is
*less* than the 218 K model already trained here. The 2 M model was trained on data that cannot
support it, and its held-out loss said so.

So `decide()` returns GROW only when the data has moved and the current model is provably
data-starved. Everything else returns HOLD with the reason. And nothing here trains: it returns a
**plan** with a cost and an acceptance bar, because training is Aryan's switch, not a default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

TOKENS_PER_PARAM = 20.0        # Chinchilla compute-optimal ratio
FLOP_FACTOR = 6.0              # C = 6ND for a forward+backward pass
#: The band around the 20-tokens-per-parameter target that counts as healthy. The optimum is flat
#: (1.5x off costs ~6% of compute), so a band is the honest representation, not a point.
LOW_RATIO = 10.0               # below this the model is oversized for its data
HIGH_RATIO = 40.0              # above this the data is rich enough to feed a bigger model


@dataclass
class Plan:
    action: str                       # GROW | HOLD | SHRINK
    current_params: int = 0
    target_params: int = 0
    tokens: int = 0
    tokens_per_param: float = 0.0
    reason: str = ""
    config: dict = field(default_factory=dict)
    flops: float = 0.0
    est_minutes_cpu: float = 0.0
    acceptance_bar: str = ""
    needs_approval: bool = True

    def __str__(self) -> str:
        return (f"{self.action}: {self.current_params:,} -> {self.target_params:,} params "
                f"({self.tokens_per_param:.1f} tokens/param) — {self.reason}")


def supported_params(tokens: int) -> int:
    """The largest model the corpus can feed at the compute-optimal ratio."""
    return max(1_000, int(tokens / TOKENS_PER_PARAM))


def tokens_per_param(params: int, tokens: int) -> float:
    return round(tokens / max(1, params), 2)


def flops(params: int, tokens: int) -> float:
    return FLOP_FACTOR * params * tokens


def config_for(params: int, vocab: int = 4000) -> dict:
    """Pick d and depth that land near a parameter budget.

    Parameter count is dominated by `vocab*d` (one tied embedding) plus the blocks, so the search is
    over (d, layers) with the real model's own formula rather than a rule of thumb.
    """
    # The vocabulary is searched too, because at small budgets the EMBEDDING is the budget: a
    # 4,000-word table alone is 256,000 parameters at d=64, so a 60,000-parameter target is
    # unreachable without shrinking the table. The first version ignored that and returned a config
    # 5.8x larger than asked for.
    best = None
    for v in (500, 1000, 2000, vocab):
        for layers in range(1, 9):
            for d in range(16, 1025, 16):
                heads = _heads_for(d)
                kv = _kv_for(heads)
                n = _params(v, d, layers, kv_heads=kv)
                if best is None or abs(n - params) < abs(best[0] - params):
                    best = (n, v, d, layers)
    n, v, d, layers = best
    heads = _heads_for(d)
    return {"vocab": v, "d": d, "layers": layers, "heads": heads, "kv_heads": _kv_for(heads)}


def _heads_for(d: int) -> int:
    """A head count that DIVIDES d, with a head dimension of at least 8.

    `d // 64` produced 5 heads for d=368, and 368/5 is not an integer — the model refuses to build.
    The head count is a divisor, not a quotient.
    """
    best = 1
    for h in range(1, 33):
        if d % h == 0 and d // h >= 8:
            if abs(h - d // 64) < abs(best - d // 64) or best == 1:
                best = h
    return max(1, best)


def _kv_for(heads: int) -> int:
    """KV heads must divide the query heads, or grouped-query attention cannot repeat the tensor."""
    best = 1
    for k in range(1, heads + 1):
        if heads % k == 0 and k <= max(1, heads // 2):
            best = k
    return best


def _params(vocab: int, d: int, layers: int, kv_heads: int = 2) -> int:
    emb = vocab * d
    attn = 3 * d * d + d * d * (kv_heads / 4.0) * 2
    hidden = int(4 * d * 2 / 3)
    mlp = 3 * d * hidden
    norm = 2 * d
    return int(emb + layers * (attn + mlp + norm))


def decide(current_params: int, tokens: int, *, failure_rate: float = 0.0,
           min_ratio: float = 0.5) -> Plan:
    """GROW only when the DATA moved. Ambition is not a reason to add parameters."""
    tpp = tokens_per_param(current_params, tokens)
    target = supported_params(tokens)
    plan = Plan("HOLD", current_params, current_params, tokens, tpp)

    if tpp < LOW_RATIO:
        # the model is bigger than the data can feed: growing makes it worse, not better
        plan.action = "SHRINK"
        plan.target_params = target
        plan.reason = (f"only {tpp:.1f} tokens per parameter against a target of {TOKENS_PER_PARAM:.0f}"
                       f" — the data cannot feed a model this size, so growth would lower quality")
        plan.config = config_for(target)
        plan.flops = flops(target, tokens)
        plan.est_minutes_cpu = _minutes(plan.flops)
        plan.acceptance_bar = "held-out must beat the current model; at this ratio it will not"
        return plan

    if tpp > HIGH_RATIO:
        # data-rich: more data arrived and the model did not follow. THIS is the only reason to grow.
        plan.action = "GROW"
        plan.target_params = target
        plan.reason = (f"{tpp:.1f} tokens per parameter — the corpus can now feed {target:,} parameters,"
                       f" which is {target / max(1, current_params):.1f}x the current model")
        plan.config = config_for(target)
        plan.flops = flops(target, tokens)
        plan.est_minutes_cpu = _minutes(plan.flops)
        plan.acceptance_bar = ("held-out cross-entropy must beat the current model by at least 0.05 nats"
                               " AND stay above the bigram bar")
        return plan

    plan.reason = (f"{tpp:.1f} tokens per parameter is inside the healthy band — the data and the model"
                   f" are in proportion, so a bigger model would be undertrained by construction")
    return plan


def _minutes(flop_count: float) -> float:
    """Rough CPU estimate from what this pod actually measured: ~1.5 GFLOP/s effective."""
    return round(flop_count / 1.5e9 / 60.0, 1)


def observe(corpus_text: str, params: int, *, failure_rate: float = 0.0) -> Plan:
    """The entry point a scheduled job calls: count the tokens it can see, then decide."""
    tokens = max(1, len(corpus_text or ""))
    return decide(params, tokens, failure_rate=failure_rate)
