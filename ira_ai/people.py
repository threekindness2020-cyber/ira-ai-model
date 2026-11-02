"""The people in her world — starting with the one the whole thing is for.

`face.py` is about *her* face. This is about everyone else, and it exists because "who is Aryan?" is
the same kind of question as "what do you look like?": it has one right answer, and a companion that
reinvents the answer each time is a companion whose account of the person she works for cannot be
trusted.

Each person is four checkable things, the same four as her own face:

  * **assets** — validated on load, never a URL invented at runtime;
  * **a description** — written once, returned verbatim;
  * **a palette** — computed from the picture by `imagery.palette_of`;
  * **provenance** — where the picture came from and in what style, so it can be replaced honestly.

Adding a second person means adding a `Person` to `PEOPLE`. Nothing else changes, which is the point.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import imagery

HERE = os.path.dirname(os.path.abspath(__file__))
# Keep the likeness files package-local; parent-directory assets disappear after wheel install.
ASSET_DIR = os.path.join(HERE, "assets")


@dataclass
class Person:
    key: str
    name: str
    role: str
    description: str
    short: str
    assets: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def asset(self, kind: str = "portrait") -> str:
        if kind not in self.assets:
            raise KeyError(f"{self.name} has no {kind!r} asset; have {sorted(self.assets)}")
        path = os.path.join(ASSET_DIR, self.assets[kind])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path

    def exists(self) -> bool:
        return all(os.path.exists(os.path.join(ASSET_DIR, f)) for f in self.assets.values())

    def palette(self, kind: str = "round", k: int = 5) -> list:
        return imagery.palette_of(self.asset(kind), k)


ARYAN = Person(
    key="aryan",
    name="Aryan",
    role="the person this is built for. He writes the code, sets the direction, and is the only one "
         "whose instruction outranks her own judgement.",
    description=(
        "Dark hair, thick and swept forward, dark brows, thin round glasses, grey-blue eyes. A pale "
        "shirt with a fine navy floral print and a dark button at the collar. Behind him a painted "
        "background in slate blue with streaks of amber and gold."
    ),
    short="Dark swept hair, round glasses, a pale floral shirt against a blue-and-gold painted wall.",
    assets={"portrait": "aryan-portrait.jpg", "round": "aryan-round.png",
            "avatar": "aryan-avatar.png"},
    provenance={
        "source": "provided by Aryan, 2026-11-01",
        "style": "illustrated portrait, not a photograph",
        "note": "his own likeness, given by him, for his own agent",
    },
)

PEOPLE = {ARYAN.key: ARYAN}


def person(key: str = "aryan") -> Person:
    if key not in PEOPLE:
        raise KeyError(f"unknown person {key!r}; have {sorted(PEOPLE)}")
    return PEOPLE[key]


def asset(key: str = "aryan", kind: str = "portrait") -> str:
    return person(key).asset(kind)


def describe(key: str = "aryan", short: bool = False) -> str:
    p = person(key)
    return p.short if short else p.description


def palette(key: str = "aryan", kind: str = "round", k: int = 5) -> list:
    return person(key).palette(kind, k)


def brief() -> str:
    """One line for a persona prompt: who he is, in the fewest words that are still true."""
    return f"{ARYAN.name}: {ARYAN.role.split('.')[0]}."
