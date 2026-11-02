"""The skill registry — built at import, gated by each skill's own selftest.

Eleven modules carry the thirty-three skills: the thirty of the old repo, plus `face`,
`people` and `reading`. They are grouped by what they compute,
not by the old folder names, because a module per old folder would have been a copy with extra
steps. `SKILLS.md` maps every old name to the kernel that replaced it.

Order is deliberate: specific matchers first, `affect` last because it matches everything.
"""
from __future__ import annotations

from .base import Registry, SkillError, SkillSpec
from . import (affect, executive, face, finance, identity, judgment, memory_skills, people,
               reading, reasoning, simlab, work)

#: Specific first. `affect` matches every message, so it can only win when nothing else does.
ORDER = (identity, finance, simlab, face, people, reading, work, executive, memory_skills,
         reasoning, judgment, affect)


def default_registry() -> Registry:
    reg = Registry()
    for mod in ORDER:
        reg.register(mod.SKILL)
    return reg


__all__ = ["Registry", "SkillSpec", "SkillError", "default_registry"]
