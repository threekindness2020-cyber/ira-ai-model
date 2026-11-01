"""The skill registry — built at import, gated by each skill's own selftest."""
from __future__ import annotations

from .base import Registry, SkillError, SkillSpec
from . import affect, finance, simlab


def default_registry() -> Registry:
    """Order matters: specific skills first, `affect` last because it matches everything."""
    reg = Registry()
    for spec in (finance.SKILL, simlab.SKILL, affect.SKILL):
        reg.register(spec)
    return reg


__all__ = ["Registry", "SkillSpec", "SkillError", "default_registry"]
