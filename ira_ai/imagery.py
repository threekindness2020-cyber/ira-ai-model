"""Shared image helpers — one palette implementation, used by every asset.

`face.py` had its own palette code and `people.py` would have had a second copy. Two implementations
of "the dominant colours of this picture" is how two pictures end up described by two different
rules, so there is exactly one here.
"""
from __future__ import annotations

import os

from PIL import Image


def palette_of(path: str, k: int = 5) -> list:
    """The dominant colours of an image, as hex — computed from the file, never chosen by hand.

    Median-cut quantisation over a 96x96 reduction: small enough to be fast, large enough that the
    result is the picture's palette rather than one pixel's luck.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        small = im.convert("RGB").resize((96, 96), Image.LANCZOS)
        quant = small.quantize(colors=max(1, min(16, k)), method=Image.MEDIANCUT)
        counts = sorted(quant.getcolors(), reverse=True)
        pal = quant.getpalette()
    out = []
    for _, idx in counts[:k]:
        r, g, b = pal[idx * 3: idx * 3 + 3]
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def size_of(path: str) -> tuple:
    with Image.open(path) as im:
        return im.size


def is_round(path: str, tolerance: int = 8) -> bool:
    """True when the corners are transparent and the centre is not — a real circular mask."""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        corners = [rgba.getpixel((0, 0))[3], rgba.getpixel((w - 1, 0))[3],
                   rgba.getpixel((0, h - 1))[3], rgba.getpixel((w - 1, h - 1))[3]]
        centre = rgba.getpixel((w // 2, h // 2))[3]
    return max(corners) <= tolerance and centre >= 255 - tolerance
