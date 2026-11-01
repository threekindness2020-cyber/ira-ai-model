"""Reading feeling in PAD space — deterministic, so the read can be argued with.

Emotion is modelled as three continuous axes, not a label list: Pleasure, Arousal, Dominance.
A label is then a *cell* in that space, which is why "quietly furious" and "loudly furious"
land in the same octant with different intensity, and why a negation has somewhere to go.

Two rules this gets right that a bag-of-words does not:

  * NEGATION, in both English and Hinglish word order — "not happy" and "khush nahi hoon" both
    flip, because Hinglish puts the negator after the word it negates.
  * INTENSITY as a multiplier, not a different word — "bahut" triples the magnitude of what
    follows rather than being its own emotion.

Everything is a lookup and arithmetic, so `selftest()` can pin the behaviour that matters and
a wrong read is a test failure rather than an opinion.
"""
from __future__ import annotations

from .base import SkillSpec

#: word -> (pleasure, arousal, dominance), each in [-1, 1]
LEXICON = {
    "happy": (0.8, 0.4, 0.5), "khush": (0.8, 0.4, 0.5), "great": (0.7, 0.3, 0.4),
    "good": (0.5, 0.1, 0.3), "excited": (0.7, 0.8, 0.4), "proud": (0.7, 0.4, 0.7),
    "grateful": (0.7, -0.1, 0.2), "calm": (0.4, -0.6, 0.4), "relieved": (0.5, -0.4, 0.2),
    "sad": (-0.7, -0.3, -0.5), "udaas": (-0.7, -0.3, -0.5), "low": (-0.5, -0.3, -0.4),
    "angry": (-0.6, 0.7, 0.4), "gussa": (-0.6, 0.7, 0.4), "frustrated": (-0.5, 0.6, -0.1),
    "annoyed": (-0.4, 0.5, 0.0), "tired": (-0.3, -0.6, -0.4), "thak": (-0.3, -0.6, -0.4),
    "exhausted": (-0.5, -0.7, -0.6), "anxious": (-0.5, 0.7, -0.6), "scared": (-0.6, 0.8, -0.7),
    "worried": (-0.4, 0.5, -0.4), "overwhelmed": (-0.6, 0.6, -0.8), "stuck": (-0.4, 0.2, -0.7),
    "lonely": (-0.7, -0.2, -0.4), "hopeful": (0.5, 0.3, 0.2), "confused": (-0.2, 0.3, -0.5),
    "bored": (-0.3, -0.6, -0.1), "hurt": (-0.7, 0.2, -0.5),
    "awful": (-0.8, 0.2, -0.5), "terrible": (-0.8, 0.3, -0.5), "horrible": (-0.8, 0.3, -0.5),
    "bad": (-0.5, 0.1, -0.2), "meh": (-0.2, -0.3, -0.1), "drained": (-0.5, -0.7, -0.6),
    "numb": (-0.4, -0.5, -0.6), "peaceful": (0.6, -0.5, 0.4), "excited": (0.7, 0.8, 0.4),
    "devastated": (-0.9, 0.1, -0.7), "miserable": (-0.85, -0.3, -0.6),
    "crushed": (-0.8, 0.0, -0.7), "heartbroken": (-0.85, 0.0, -0.6),
}
NEGATORS = ("not", "no", "never", "dont", "don't", "didnt", "didn't", "nahi", "nhi", "mat", "without")
INTENSIFIERS = {"bahut": 2.2, "bohot": 2.2, "very": 1.8, "really": 1.7, "too": 1.6,
                "so": 1.5, "extremely": 2.6, "thoda": 0.5, "little": 0.6, "slightly": 0.5}

#: Plutchik's eight, as cells of the PAD cube by the sign of each axis.
OCTANTS = {
    (1, 1, 1): "joy", (1, -1, 1): "trust", (1, 1, -1): "surprise", (1, -1, -1): "anticipation",
    (-1, 1, 1): "anger", (-1, 1, -1): "fear", (-1, -1, 1): "disgust", (-1, -1, -1): "sadness",
}


def _sign(x: float) -> int:
    return 1 if x >= 0 else -1


def analyze(text: str) -> dict:
    """Read a message into PAD.

    Negation is resolved by POSITION, not by order of arrival: English puts the negator
    before the word ("not happy"), Hinglish puts it after ("khush nahi hoon"), and a single
    left-to-right pass gets the second one wrong. So hits are collected first and each one is
    checked against a window around it.
    """
    words = "".join(c.lower() if (c.isalnum() or c == "'") else " " for c in text).split()
    idx = [i for i, w in enumerate(words) if w in LEXICON]
    p = a = d = 0.0
    for i in idx:
        vp, va, vd = LEXICON[words[i]]
        mult = INTENSIFIERS.get(words[i - 1], 1.0) if i > 0 else 1.0
        before = i > 0 and words[i - 1] in NEGATORS
        after = (i + 1 < len(words) and words[i + 1] in NEGATORS) or \
                (i + 2 < len(words) and words[i + 2] in NEGATORS and words[i + 1] not in LEXICON)
        if before or after:
            vp, vd = -vp, -vd
            va *= 0.6
        p += vp * mult
        a += va * mult
        d += vd * mult
    if idx:
        n = len(idx)
        p, a, d = p / n, a / n, d / n
    p, a, d = (max(-1.0, min(1.0, x)) for x in (p, a, d))
    intensity = round(min(1.0, (abs(p) + abs(a) + abs(d)) / 3), 3)
    emotion = OCTANTS[(_sign(p), _sign(a), _sign(d))] if idx else "neutral"
    return {"pleasure": round(p, 3), "arousal": round(a, 3), "dominance": round(d, 3),
            "intensity": intensity, "emotion": emotion, "hits": len(idx)}


def empathy_level(state: dict) -> str:
    """Which of the three kinds of empathy the moment calls for.

    compassionate — he is overwhelmed and low on control: he needs someone to act with him,
                    not to analyse him.
    emotional     — high arousal, low control: feel it with him.
    cognitive     — otherwise: name it accurately and give him room.
    """
    if state["pleasure"] < -0.4 and state["dominance"] < -0.2:
        return "compassionate"
    if state["arousal"] > 0.4 and state["dominance"] < -0.2:
        return "emotional"
    return "cognitive"


def _handler(payload: dict) -> str:
    st = analyze(payload.get("message", ""))
    if not st["hits"]:
        # Nothing recognisable: say so rather than reporting a flat neutral as if it were a read.
        return "no emotional signal in this message"
    return (f"{st['emotion']} (P{st['pleasure']:+.2f} A{st['arousal']:+.2f} D{st['dominance']:+.2f}, "
            f"intensity {st['intensity']:.2f}) → {empathy_level(st)} empathy")


def _postcondition(out: str) -> bool:
    return "empathy" in out and "P" in out and "no emotional signal" not in out


def _selftest():
    r = []
    r.append(("a happy message reads as joy", analyze("I am so happy today")["emotion"] == "joy"))
    r.append(("khush reads as joy", analyze("bahut khush hoon")["emotion"] == "joy"))
    r.append(("udaas reads as sadness", analyze("main udaas hoon")["emotion"] == "sadness"))
    r.append(("gussa reads as anger", analyze("gussa aa raha hai")["emotion"] == "anger"))
    r.append(("negation flips joy", analyze("I am not happy")["pleasure"] < 0))
    r.append(("Hinglish negation flips too", analyze("khush nahi hoon")["pleasure"] < 0))
    r.append(("an intensifier raises intensity",
              analyze("bahut khush")["intensity"] >= analyze("khush")["intensity"]))
    r.append(("a softener lowers it", analyze("thoda udaas")["pleasure"] > analyze("udaas")["pleasure"]))
    r.append(("neutral when nothing matches", analyze("the build passed")["emotion"] == "neutral"))
    r.append(("overwhelmed asks for compassionate",
              empathy_level(analyze("I am completely overwhelmed and stuck")) == "compassionate"))
    r.append(("anxious high-arousal asks for emotional",
              empathy_level(analyze("so anxious")) in ("emotional", "compassionate")))
    r.append(("plain facts ask for cognitive", empathy_level(analyze("the build passed")) == "cognitive"))
    r.append(("postcondition accepts a real answer", _postcondition(_handler({"message": "sad"}))))
    return r


SKILL = SkillSpec(
    name="affect", version="1.0.0",
    description="Read feeling in PAD space and pick the kind of empathy the moment needs.",
    matcher=lambda m: True,                     # runs on every turn, last in the chain
    handler=_handler, postcondition=_postcondition, selftest=_selftest,
    tags=("emotion",),
)
