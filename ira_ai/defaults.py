"""The default model size — one place, so nothing drifts.

Ira's default is now ~2 million parameters. That number is a decision, so it lives in one constant
rather than in a dozen argparse defaults that slowly disagree with each other:

    d=240, layers=3, heads=4, kv_heads=2, ctx=64  ->  1,964,280 parameters

Why this shape and not another: `d=240, L=3` is the closest config to two million at a 64-token
context (35,720 short), and it is shallower than the alternative that lands equally close (d=208,
L=4, 1,957,488) — one fewer layer means fewer sequential steps per token, which is what matters on
CPU.

The cost of the default, measured on this hardware: **0.35 s/step** at batch 8. A run that clears the
bigram bar needs roughly 2,500 steps, so ~15 minutes — which is why `train.py` gained `--save-every`
and `--resume`, and why the scheduled jobs pass an explicit step count rather than relying on this.
"""
from __future__ import annotations

from .model import Config

#: Byte-level language model default (the medical/domain corpus trainer).
DEFAULT_MODEL = dict(d=240, layers=3, heads=4, kv_heads=2, ctx=64, batch=8)

#: Chat model default: d=192, L=3 with a 4,000-word vocabulary -> 1,986,144 parameters (13,856 short
#: of two million). A word-level embedding table costs more per dimension than a byte table, so the
#: width comes down to keep the total at the same budget.
DEFAULT_CHAT = dict(d=192, layers=3, heads=4, kv_heads=2, ctx=128, batch=8)

#: What the two above are *for*, stated once so a report can quote it.
TARGET_PARAMS = 2_000_000


def config(**overrides) -> Config:
    """The default Config, with anything overridden."""
    kw = dict(vocab=256, **DEFAULT_MODEL)
    kw.pop("batch", None)
    kw.update(overrides)
    return Config(**kw)


def params(**overrides) -> int:
    from .model import Model
    return Model(config(**overrides)).n_params()
