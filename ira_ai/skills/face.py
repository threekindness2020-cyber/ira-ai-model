"""Her face as a skill — so "what do you look like?" has one answer, and it is the true one."""
from __future__ import annotations

from .. import face as face_mod
from .base import SkillSpec


def _op(message: str) -> str:
    m = (message or "").lower()
    if "colour" in m or "color" in m or "palette" in m:
        return "palette"
    if "short" in m or "one line" in m or "quickly" in m:
        return "short"
    if "picture" in m or "image" in m or "asset" in m or "file" in m:
        return "asset"
    return "full"


def _handler(payload: dict) -> str:
    op = payload.get("op") or _op(payload.get("message", ""))
    if op == "palette":
        return "the colours of that picture, taken from the picture: " + ", ".join(face_mod.palette())
    if op == "asset":
        return f"{face_mod.asset('full')} — and a round crop at {face_mod.asset('round')}"
    if op == "short":
        return face_mod.describe(short=True)
    return face_mod.describe()


def _postcondition(out: str) -> bool:
    return bool(out) and ("hair" in out.lower() or "colour" in out.lower() or "ira-face" in out.lower())


def _selftest():
    r = []
    r.append(("the assets exist on disk", face_mod.exists()))
    r.append(("the description is stable", face_mod.describe() == face_mod.describe()))
    r.append(("the short description is short", len(face_mod.describe(short=True)) < 200))
    r.append(("the palette is derived hex", all(c.startswith("#") and len(c) == 7
                                                for c in face_mod.palette())))
    r.append(("an unknown asset kind is refused", _raises(lambda: face_mod.asset("sideways"))))
    r.append(("the handler answers the question", _postcondition(_handler({"op": "full"}))))
    return r


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


SKILL = SkillSpec(
    name="face",
    version="1.0",
    description="her face: the asset, a stable description, and the colours taken from the image",
    matcher=lambda m: any(w in m.lower() for w in
                          ("what do you look like", "your face", "show me your face",
                           "how do you look", "describe your face", "your picture",
                           "your hair", "your eyes", "your colour", "your color")),
    handler=_handler,
    postcondition=_postcondition,
    selftest=_selftest,
)
