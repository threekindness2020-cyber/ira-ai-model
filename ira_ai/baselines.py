"""The bar. A language model earns its parameters by beating a table of adjacent pairs.

WHY THIS FILE EXISTS BEFORE THE MODEL. The previous project trained a 282-symbol model
that reported "loss 5.64" for days. Read against the uniform floor ln(282) = 5.6419 that
looks like "almost there". Read against a bigram on the same text -- 2.5978 -- it is three
nats worse than counting the character before. Nobody noticed, because the only reference
in the pipeline was the floor, and a bar that easy cannot fail.

So the reference is defined first, in one place, and the training loop prints all three
numbers every time: uniform, bigram, model. The verdict is the last one.
"""
from __future__ import annotations

import collections
import math


def _ints(ids):
    """Accept a list, a tuple or a tensor. A tensor used directly as a dict key makes every
    element its own key -- 590k of them -- and that is a MemoryError, not a slow path."""
    return [int(x) for x in ids]


def uniform_loss(vocab: int) -> float:
    """A model that has learned nothing: every symbol equally likely."""
    return math.log(max(2, int(vocab)))


def unigram_loss(train_ids, eval_ids, vocab: int, k: float = 0.5) -> float:
    """Predict from corpus-wide frequency. No context at all."""
    train_ids, eval_ids = _ints(train_ids), _ints(eval_ids)
    counts = collections.Counter(train_ids)
    n = sum(counts.values()) or 1
    v = max(2, int(vocab))
    total = 0.0
    for x in eval_ids:
        p = (counts.get(x, 0) + k) / (n + k * v)
        total -= math.log(p)
    return total / max(1, len(eval_ids))


def bigram_loss(train_ids, eval_ids, vocab: int, k: float = 0.5) -> float:
    """Predict from the single previous symbol. One symbol of context.

    Add-k smoothing (k = 0.5) rather than a floor of 1.0/v, so an unseen pair costs a
    finite amount instead of infinity: with k -> 0 the baseline looks arbitrarily bad on
    any text with a rare transition, which is the opposite of a fair bar.
    """
    train_ids, eval_ids = _ints(train_ids), _ints(eval_ids)
    v = max(2, int(vocab))
    pairs: dict = collections.defaultdict(collections.Counter)
    totals: dict = collections.defaultdict(int)
    for a, b in zip(train_ids, train_ids[1:]):
        pairs[a][b] += 1
        totals[a] += 1
    total = 0.0
    for a, b in zip(eval_ids, eval_ids[1:]):
        p = (pairs[a].get(b, 0) + k) / (totals.get(a, 0) + k * v)
        total -= math.log(p)
    return total / max(1, len(eval_ids) - 1)


def verdict(model_loss: float, base: dict) -> dict:
    """Plain answer, with the margin that justifies it.

    Positive `vs_bigram` is the only pass. Anything else is a model that has not earned
    its parameters, however good the loss curve looked.
    """
    d_uni = round(base["unigram"] - model_loss, 4)
    d_bi = round(base["bigram"] - model_loss, 4)
    if model_loss >= base["unigram"]:
        state, says = "NO BETTER THAN UNIGRAM", (
            "It has learned symbol frequencies and nothing else. It is not reading its input.")
    elif d_bi <= 0:
        state, says = "BEATS UNIGRAM, LOSES TO BIGRAM", (
            "It uses some context but less than the single previous symbol. More steps, or a "
            "better recipe for this data, is what it needs -- not more capacity.")
    else:
        state, says = "USES CONTEXT", "It beats the bigram, so it is genuinely conditioning on its window."
    return {"state": state, "says": says, "vs_unigram": d_uni, "vs_bigram": d_bi,
            "model": round(model_loss, 4), "unigram": round(base["unigram"], 4),
            "bigram": round(base["bigram"], 4), "pass": d_bi > 0}


def split(ids, held_frac: float = 0.2, blocks: int = 10):
    """Held-out drawn from ACROSS the text, in contiguous blocks.

    Contiguous because a symbol model needs real text to score; spread because one feed
    must not be the whole test set. The previous project learned this the hard way: a
    held-out slice taken as the tail of a concatenated corpus was one entire source while
    training was another, and the resulting domain shift was reported as "the model is not
    learning" for days.
    """
    n = len(ids)
    if n < 100:
        cut = max(1, int(n * (1 - held_frac)))
        return ids[:cut], ids[cut:]
    held_total = max(1, int(n * held_frac))
    seg = max(1, held_total // blocks)
    stride = n / blocks
    train, held, prev = [], [], 0
    for i in range(blocks):
        mid = int((i + 0.5) * stride)
        h0 = max(prev, mid - seg // 2)
        h1 = min(n, h0 + seg)
        if h1 <= h0:
            continue
        train.extend(ids[prev:h0])
        held.extend(ids[h0:h1])
        prev = h1
    train.extend(ids[prev:])
    return train, held
