"""Her face — the asset, a stable description of it, and its colours.

A companion that cannot answer "what do you look like?" without inventing something is a companion
whose self-description is a hallucination. So the face is three things, all checkable:

  * **the asset** — one file per use, validated on load, never a URL invented at runtime;
  * **the description** — written once, stored here, and returned verbatim, so the answer is the same
    every time it is asked;
  * **the palette** — computed from the image itself rather than picked by hand, so the UI can match
    her without anyone deciding what colour her hair "should" be.

Provenance is recorded rather than assumed. If a face has no stated origin it cannot be replaced
honestly later, and an assistant's likeness is exactly the kind of thing that should be traceable.
"""
from __future__ import annotations

import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(os.path.dirname(HERE), "assets")

ASSETS = {
    "full": "ira-face.jpg",          # the portrait
    "round": "ira-face-round.png",   # circular crop, transparent corners — chat bubbles
    "avatar": "ira-face-avatar.png", # 128px, app icon / notification
}

PROVENANCE = {
    "source": "provided by Aryan, 2026-11-01",
    "authorship": "unstated — treat as an asset, not a photograph of a known person until said otherwise",
    "note": "if this depicts a real individual, her consent is what makes it usable",
}

#: Written once and returned unchanged. A description that drifts is a description nobody can trust,
#: and "what do you look like" is a question with one right answer.
DESCRIPTION = (
    "Dark hair pulled back in a loose ponytail, dark brown eyes, warm brown skin, a small stud in "
    "each ear. A soft lilac sleeveless top with a little butterfly stitched at the shoulder, high "
    "denim jeans with a black belt, a round white bag on a long strap, sunglasses in one hand. "
    "Standing on wet sand with the sea behind me and the light coming off the water."
)

SHORT = "Dark hair in a ponytail, dark eyes, a lilac top and denim — on a beach, squinting a little."


def asset(kind: str = "full") -> str:
    """Path to a face asset. Raises on an unknown kind rather than returning a wrong picture."""
    if kind not in ASSETS:
        raise KeyError(f"unknown face asset {kind!r}; have {sorted(ASSETS)}")
    path = os.path.join(ASSET_DIR, ASSETS[kind])
    if not os.path.exists(path):
        raise FileNotFoundError(f"face asset missing: {path}")
    return path


def exists() -> bool:
    return all(os.path.exists(os.path.join(ASSET_DIR, f)) for f in ASSETS.values())


def describe(short: bool = False) -> str:
    return SHORT if short else DESCRIPTION


def size(kind: str = "full") -> tuple:
    with Image.open(asset(kind)) as im:
        return im.size


def palette(kind: str = "round", k: int = 5) -> list:
    """The dominant colours of the actual image, as hex — computed, not chosen.

    A hand-picked palette drifts from the picture the moment the picture changes; this one cannot.
    """
    with Image.open(asset(kind)) as im:
        small = im.convert("RGB").resize((96, 96), Image.LANCZOS)
        quant = small.quantize(colors=max(1, min(16, k)), method=Image.MEDIANCUT)
        counts = sorted(quant.getcolors(), reverse=True)
        pal = quant.getpalette()
    out = []
    for _, idx in counts[:k]:
        r, g, b = pal[idx * 3: idx * 3 + 3]
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def brief() -> str:
    """One line for a persona prompt: who she is, in the smallest number of words that is true."""
    return f"face: {SHORT}"
