"""Voice — the prosody plan for speaking an answer, and the rules that make it speakable.

The repo has no audio, and this does not add any: what it adds is the layer that sits between the text
and any speech engine, which is the part that decides whether she sounds like a person or like a
paragraph being read. That layer is **prosody** — pitch, timing, pausing, rate, emphasis — and it is
expressible in a standard markup (SSML) that every speech service accepts, or as plain pause markers
for the engines that do not.

Three rules taken from what actually moves synthetic speech, each of them a rule because it is a
common failure:

1. **End every sentence with terminal punctuation.** An unterminated final clause loses its last
   word, most visibly when the last word is a number.
2. **Spell or split numbers.** "1500" may be read "fifteen hundred" or "one thousand five hundred" and
   the engine decides; "one thousand five hundred" cannot be misread. Long digit runs get a break.
3. **Punctuation is delivery, not decoration.** A comma is a weak break, a full stop a medium one, a
   paragraph a strong one — so the pauses are derived from the text rather than sprinkled onto it.

Emotion reaches the voice through the same expression profile the written answer uses, so she does not
say something softly and sound cheerful about it.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

#: Rate and pitch by energy. Low energy is slower and lower — a tired voice is not a loud one.
RATE_BY_ENERGY = [(0.25, "-18%"), (0.45, "-8%"), (0.65, "0%"), (0.85, "+8%"), (1.01, "+15%")]
PITCH_BY_WARMTH = [(0.3, "-2st"), (0.6, "0st"), (0.85, "+1st"), (1.01, "+2st")]


def _band(value: float, table: list) -> str:
    for edge, label in table:
        if value < edge:
            return label
    return table[-1][1]


def spell_number(n: int) -> str:
    """Spell an integer. Below a thousand, exactly; above it, digit by digit in groups."""
    if n < 0:
        return "minus " + spell_number(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return TENS[t] + ("" if r == 0 else f" {ONES[r]}")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{ONES[h]} hundred" + ("" if r == 0 else f" and {spell_number(r)}")
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{spell_number(th)} thousand" + ("" if r == 0 else f" {spell_number(r)}")
    m, r = divmod(n, 1_000_000)
    return f"{spell_number(m)} million" + ("" if r == 0 else f" {spell_number(r)}")


def expand_numbers(text: str, spell_under: int = 100) -> str:
    """Spell small numbers; leave large ones as digits but grouped so they can be read in parts."""
    def repl(m):
        raw = m.group(0).replace(",", "")
        try:
            n = int(raw)
        except ValueError:
            return m.group(0)
        if n <= spell_under:
            return spell_number(n)
        # group from the RIGHT in threes: 97500 is "97 500", not "975 00"
        return f"{n:,}".replace(",", " ")
    return re.sub(r"\b\d[\d,]*\b", repl, text or "")


def sentences(text: str) -> list:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]
    return parts or [""]


def _ensure_terminal(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    return s if s[-1] in ".!?" else s + "."


def _emphasis(sentence: str) -> str:
    """Numbers and negations carry the meaning in a spoken sentence, so they are marked."""
    out = re.sub(r"\b(not|never|no|cannot|can't|won't|don't)\b", r'<emphasis level="strong">\1</emphasis>',
                 sentence, flags=re.I)
    out = re.sub(r"\b(\d[\d ]*)\b", r'<emphasis level="moderate">\1</emphasis>', out)
    return out


def plan(text: str, *, energy: float = 0.5, warmth: float = 0.5, drama: float = 0.2,
         hour: int = 12, spell_under: int = 100) -> str:
    """Build an SSML document from an answer and the state she is in.

    The prosody comes from the same profile the written voice uses, so the sound and the words agree.
    """
    rate = _band(energy, RATE_BY_ENERGY)
    pitch = _band(warmth, PITCH_BY_WARMTH)
    if hour >= 23 or hour < 6:
        rate = "-15%"                       # late at night she is slower, not livelier
        pitch = "-2st"
    body = expand_numbers(text, spell_under=spell_under)
    sents = [_ensure_terminal(s) for s in sentences(body)]
    chunks = []
    for i, s in enumerate(sents):
        chunks.append(f"<s>{_emphasis(s)}</s>")
        if i < len(sents) - 1:
            # a comma-heavy sentence gets a weak break inside it; the sentence boundary is medium
            if "," in s:
                chunks.append('<break strength="weak"/>')
            chunks.append('<break strength="medium"/>')
    inner = "".join(chunks)
    return (f'<speak><prosody rate="{rate}" pitch="{pitch}">{inner}</prosody></speak>')


def to_plain(text: str, *, energy: float = 0.5, hour: int = 12) -> str:
    """Pause markers instead of SSML, for engines that take plain text.

    The marker is seconds and the value comes from the same energy curve, so the two paths agree on
    how long a pause a sentence boundary deserves.
    """
    pause = "0.6" if energy < 0.45 else "0.4"
    if hour >= 23 or hour < 6:
        pause = "0.7"
    sents = [_ensure_terminal(s) for s in sentences(expand_numbers(text))]
    return f" <|{pause}|> ".join(sents)


def is_well_formed(ssml: str) -> bool:
    """A speech service rejects malformed markup, so this is checked rather than assumed."""
    try:
        root = ET.fromstring(ssml)
    except ET.ParseError:
        return False
    return root.tag == "speak"


def plan_for_profile(text: str, profile: dict, *, hour: int = 12) -> str:
    """The convenience path: an expression profile from `emotions.profile()` goes straight in."""
    return plan(text, energy=float(profile.get("energy", 0.5)),
                warmth=float(profile.get("warmth", 0.5)),
                drama=float(profile.get("drama", 0.2)), hour=hour)
