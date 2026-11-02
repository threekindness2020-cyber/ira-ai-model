"""Who she is, as a skill — so "what's your name" has one answer and it is hers."""
from __future__ import annotations

from .. import identity as id_mod
from .base import SkillSpec


def _op(message: str) -> str:
    m = (message or "").lower()
    if any(w in m for w in ("what can you do", "capabilit", "skills", "what are you able")):
        return "capabilities"
    if any(w in m for w in ("your name", "who are you", "what are you", "introduce yourself",
                            "what is your name", "who am i talking")):
        return "who"
    if any(w in m for w in ("where are you from", "who built you", "who made you", "origin")):
        return "origin"
    if any(w in m for w in ("not a", "what are you not")):
        return "not"
    return "who"


def _handler(payload: dict) -> str:
    i = id_mod.identity()
    op = payload.get("op") or _op(payload.get("message", ""))
    if op == "capabilities":
        c = i.capabilities()
        return f"{i.name} — {len(c['skills'])} skills: {', '.join(c['skills'])}."
    if op == "origin":
        o = i.origin
        return (f"I'm {i.name}, built by {o['built_by']} from scratch in {o['repo']}. "
                f"My default model is {o['default_model']}.")
    if op == "not":
        return i.not_
    return f"I'm {i.name}. {i.about}"


def _postcondition(out: str) -> bool:
    return "ira" in (out or "").lower()


def _selftest():
    i = id_mod.identity()
    r = [
        ("she has a name", i.name == "Ira"),
        ("she knows what she is", "companion" in id_mod.KIND),
        ("her self-description is stable", i.describe() == i.describe()),
        ("her face resolves", bool(i.face()["assets"])),
        ("the person beside her resolves", i.beside_me()["name"] == "Aryan"),
        ("her capability list comes from the module list, not a literal",
         len(i.skills()) >= 10 and "identity" in i.skills()),
        ("the handler answers the name question", _postcondition(_handler({"op": "who"}))),
        ("she says what she is not", "chatbot" in _handler({"op": "not"}).lower()),
    ]
    return r


SKILL = SkillSpec(
    name="identity",
    version="1.0",
    description="who Ira is: her name, what she is, what she is not, what she can do, where she came from",
    matcher=lambda m: any(w in m.lower() for w in
                          ("your name", "who are you", "what are you", "introduce yourself",
                           "what can you do", "what are you not", "who built you",
                           "where are you from", "what is your name")),
    handler=_handler,
    postcondition=_postcondition,
    selftest=_selftest,
)
