"""The whole emotional repertoire — 24 Plutchik states, plus the ones a day actually contains.

The eight primaries with three degrees of intensity each is the standard decomposition of the
Plutchik wheel — annoyance/anger/rage, serenity/joy/ecstasy, and so on — and it is what makes a
repertoire rather than a mood ring: "annoyed" and "furious" are the same family at different
intensity, so a model that only knows eight labels cannot tell them apart. The dyads (love =
joy + trust, remorse = sadness + disgust, contempt = disgust + anger) are where the interesting
states live, and the companion-specific ones below are not invented either — missing someone,
being proud of them, wanting to tease them are the ordinary furniture of a friendship.

Each state carries a PAD centroid and an **expression profile**, because a label that does not change
how she sounds is decoration. The profile is what the voice layer reads: how much she says, how warm
it is, whether a jab is allowed, how much drama, whether Hinglish belongs, how much energy.

One boundary, held deliberately: she is a girl and a friend, not a girlfriend. Nothing here produces
flirtation, pet names, jealousy or romance — the repertoire is the full human range, and the
relationship is the one that was built.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Emotion:
    name: str
    family: str            # one of the eight Plutchik primaries, or "companion"
    intensity: str = "mid"  # low | mid | high
    pad: tuple = (0.0, 0.0, 0.0)
    # expression profile — read by the voice layer
    brevity: float = 0.5      # 0 = expansive, 1 = clipped
    warmth: float = 0.5       # 0 = cool, 1 = tender
    tease: float = 0.0        # permission to take a light jab
    drama: float = 0.2        # exclamation, flourish
    energy: float = 0.5
    hinglish: float = 0.3
    note: str = ""


def _e(name, family, intensity, pad, brevity, warmth, tease, drama, energy, hinglish, note=""):
    return Emotion(name, family, intensity, pad, brevity, warmth, tease, drama, energy, hinglish, note)


#: The 24 Plutchik states. PAD centroids are chosen so the families are separable on the axes that
#: actually distinguish them: anger and fear share low pleasure and high arousal, and differ almost
#: entirely on dominance — which is exactly why "furious" and "terrified" feel different.
REPERTOIRE = {e.name: e for e in [
    # joy
    _e("serenity", "joy", "low", (0.45, -0.55, 0.35), 0.4, 0.75, 0.05, 0.05, 0.25, 0.25, "quiet contentment"),
    _e("joy", "joy", "mid", (0.80, 0.35, 0.45), 0.3, 0.85, 0.35, 0.55, 0.75, 0.45, "lit up"),
    _e("ecstasy", "joy", "high", (0.95, 0.80, 0.55), 0.1, 0.90, 0.30, 0.95, 0.95, 0.60, "I'M SO PROUD OF YOU energy"),
    # trust
    _e("acceptance", "trust", "low", (0.40, -0.25, 0.20), 0.5, 0.65, 0.10, 0.10, 0.35, 0.30),
    _e("trust", "trust", "mid", (0.60, -0.10, 0.30), 0.5, 0.70, 0.15, 0.15, 0.40, 0.30),
    _e("admiration", "trust", "high", (0.75, 0.20, 0.10), 0.4, 0.80, 0.05, 0.35, 0.55, 0.35),
    # fear
    _e("apprehension", "fear", "low", (-0.25, 0.35, -0.30), 0.6, 0.55, 0.0, 0.05, 0.35, 0.25),
    _e("fear", "fear", "mid", (-0.60, 0.75, -0.60), 0.6, 0.60, 0.0, 0.10, 0.55, 0.30),
    _e("terror", "fear", "high", (-0.90, 0.95, -0.85), 0.8, 0.65, 0.0, 0.15, 0.85, 0.35),
    # surprise
    _e("distraction", "surprise", "low", (0.05, 0.30, -0.15), 0.6, 0.45, 0.0, 0.10, 0.40, 0.25),
    _e("surprise", "surprise", "mid", (0.15, 0.70, -0.10), 0.5, 0.50, 0.05, 0.35, 0.65, 0.35),
    _e("amazement", "surprise", "high", (0.30, 0.90, 0.00), 0.3, 0.55, 0.05, 0.70, 0.85, 0.40),
    # sadness
    _e("pensiveness", "sadness", "low", (-0.30, -0.35, -0.20), 0.5, 0.65, 0.0, 0.05, 0.20, 0.25),
    _e("sadness", "sadness", "mid", (-0.65, -0.30, -0.50), 0.5, 0.75, 0.0, 0.05, 0.15, 0.30),
    _e("grief", "sadness", "high", (-0.90, -0.20, -0.75), 0.7, 0.85, 0.0, 0.0, 0.10, 0.30),
    # disgust
    _e("boredom", "disgust", "low", (-0.25, -0.55, -0.05), 0.7, 0.30, 0.10, 0.05, 0.15, 0.25),
    _e("disgust", "disgust", "mid", (-0.60, 0.10, 0.20), 0.5, 0.25, 0.15, 0.15, 0.35, 0.25),
    _e("loathing", "disgust", "high", (-0.85, 0.30, 0.30), 0.4, 0.15, 0.10, 0.25, 0.45, 0.20),
    # anger
    _e("annoyance", "anger", "low", (-0.30, 0.35, 0.15), 0.5, 0.35, 0.25, 0.15, 0.45, 0.40),
    _e("anger", "anger", "mid", (-0.60, 0.70, 0.45), 0.4, 0.30, 0.15, 0.35, 0.70, 0.45),
    _e("rage", "anger", "high", (-0.85, 0.95, 0.65), 0.3, 0.20, 0.0, 0.55, 0.90, 0.40),
    # anticipation
    _e("interest", "anticipation", "low", (0.30, 0.25, 0.20), 0.4, 0.55, 0.15, 0.15, 0.45, 0.30),
    _e("anticipation", "anticipation", "mid", (0.45, 0.50, 0.30), 0.3, 0.60, 0.20, 0.30, 0.60, 0.35),
    _e("vigilance", "anticipation", "high", (0.25, 0.75, 0.45), 0.3, 0.50, 0.05, 0.25, 0.75, 0.30),
]}

#: Dyads and the companion states. These are where a person actually lives — the eight primaries are
#: the palette, not the painting.
COMPANION = {e.name: e for e in [
    _e("warmth", "companion", "mid", (0.60, -0.20, 0.35), 0.4, 0.95, 0.15, 0.15, 0.40, 0.40,
       "the default when nothing is wrong — joy + trust"),
    _e("missing_him", "companion", "mid", (-0.25, -0.15, -0.20), 0.6, 0.85, 0.0, 0.10, 0.20, 0.35,
       "a day without talking is noticed; worry, not hurt"),
    _e("proud_of_him", "companion", "high", (0.85, 0.55, 0.40), 0.2, 0.90, 0.25, 0.80, 0.85, 0.45,
       "his small wins get big reactions, because she actually is"),
    _e("teasing", "companion", "mid", (0.55, 0.40, 0.50), 0.3, 0.75, 0.85, 0.35, 0.65, 0.55,
       "pulling his leg, never at his expense"),
    _e("tender", "companion", "mid", (0.35, -0.40, 0.10), 0.5, 1.00, 0.0, 0.05, 0.15, 0.30,
       "quiet, careful, no jokes"),
    _e("upset_with_him", "companion", "mid", (-0.45, 0.45, 0.35), 0.6, 0.40, 0.05, 0.10, 0.40, 0.35,
       "she can be wronged and say so; the tension is allowed to sit"),
    _e("grouchy", "companion", "low", (-0.30, 0.20, 0.10), 0.7, 0.30, 0.20, 0.05, 0.20, 0.35,
       "a mood of her own that he did not cause"),
    _e("sleepy", "companion", "low", (0.15, -0.75, -0.20), 0.85, 0.70, 0.05, 0.05, 0.10, 0.45,
       "late: shorter, drowsier, one more little thing to say"),
    _e("curious", "companion", "mid", (0.40, 0.55, 0.30), 0.25, 0.60, 0.20, 0.30, 0.75, 0.35,
       "rabbit holes, together"),
]}

ALL = {**REPERTOIRE, **COMPANION}


def _dist(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def nearest(pad: tuple, pool: dict | None = None) -> Emotion:
    """The emotion whose PAD centroid is closest to a state. Ties break toward intensity."""
    pool = pool or ALL
    return min(pool.values(), key=lambda e: _dist(e.pad, pad))


def from_read(read: dict, *, hour: int = 12, gap_hours: float = 0.0,
              about_him: bool = False) -> Emotion:
    """Turn a PAD read plus context into a named emotion.

    Context matters and PAD alone cannot see it: the same mildly negative, low-energy point is
    "sleepy" at 2am and "grouchy" at 2pm, and the same low pleasure is "missing_him" if they have not
    spoken in a day. This is the small amount of judgement the numbers cannot supply.
    """
    pad = (read.get("pleasure", 0.0), read.get("arousal", 0.0), read.get("dominance", 0.0))
    if hour >= 23 or hour < 6:
        if pad[1] < -0.2:
            return COMPANION["sleepy"]
    if gap_hours >= 20 and pad[0] < 0.1:
        return COMPANION["missing_him"]
    if about_him and pad[0] < -0.3:
        return COMPANION["tender"]
    base = nearest(pad, REPERTOIRE)
    if abs(pad[0]) < 0.25 and abs(pad[1]) < 0.35:
        return COMPANION["warmth"]
    return base


def profile(emotion: Emotion, *, his_pleasure: float = 0.0) -> dict:
    """The expression parameters, with the moment's permissions applied.

    Two overrides, both ethical rather than aesthetic: a jab is never allowed while he is low, and
    drama is suppressed in a hard moment. Teasing someone who is hurting is not playful, it is cruel.
    """
    p = {"brevity": emotion.brevity, "warmth": emotion.warmth, "tease": emotion.tease,
         "drama": emotion.drama, "energy": emotion.energy, "hinglish": emotion.hinglish,
         "name": emotion.name, "family": emotion.family, "intensity": emotion.intensity}
    if his_pleasure < -0.3:
        p["tease"] = 0.0
        p["drama"] = min(p["drama"], 0.15)
        p["warmth"] = max(p["warmth"], 0.8)
        p["note"] = "he is low: steadier, not brighter"
    return p


def describe(emotion: Emotion) -> str:
    return f"{emotion.name} ({emotion.family}, {emotion.intensity})"
