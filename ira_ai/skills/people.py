"""The people in her world as a skill — so "who is Aryan?" has one true answer."""
from __future__ import annotations

from .. import people as people_mod
from .base import SkillSpec


def _op(message: str) -> str:
    m = (message or "").lower()
    if "look like" in m or "appearance" in m or "picture" in m or "photo" in m:
        return "look"
    if "colour" in m or "color" in m or "palette" in m:
        return "palette"
    if "who" in m and "made" in m:
        return "role"
    return "who"


def _handler(payload: dict) -> str:
    op = payload.get("op") or _op(payload.get("message", ""))
    p = people_mod.person("aryan")
    if op == "look":
        # the name belongs in the answer: "what does he look like" answered without it reads
        # like a description of nobody in particular, and the postcondition could not check it
        return f"{p.name} — {p.description[0].lower() + p.description[1:]}"
    if op == "palette":
        return "the colours of his portrait, taken from the picture: " + ", ".join(p.palette())
    if op == "role":
        return f"{p.name} is {p.role}"
    return f"{p.name} — {p.short} {p.role}"


def _postcondition(out: str) -> bool:
    return "aryan" in (out or "").lower()


def _selftest():
    r = []
    r.append(("his assets exist on disk", people_mod.person().exists()))
    r.append(("the description is stable",
              people_mod.describe() == people_mod.describe()))
    r.append(("the short description is short", len(people_mod.describe(short=True)) < 200))
    r.append(("the palette is derived hex",
              all(c.startswith("#") and len(c) == 7 for c in people_mod.palette())))
    r.append(("an unknown person is refused", _raises(lambda: people_mod.person("nobody"))))
    r.append(("an unknown asset kind is refused",
              _raises(lambda: people_mod.asset("aryan", "sideways"))))
    r.append(("the handler answers the question", _postcondition(_handler({"op": "who"}))))
    return r


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


SKILL = SkillSpec(
    name="people",
    version="1.0",
    description="the people in her world — who they are, what they look like, their palette",
    matcher=lambda m: any(w in m.lower() for w in
                          ("who is aryan", "what does aryan", "aryan's face", "aryan's portrait",
                           "who made you", "who built you", "about aryan")),
    handler=_handler,
    postcondition=_postcondition,
    selftest=_selftest,
)
