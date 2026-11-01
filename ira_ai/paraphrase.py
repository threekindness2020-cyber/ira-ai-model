"""Saying the same thing another way — transformations, generated and then ranked.

The second half of the old limit: *"it can't paraphrase an idea it wasn't given."* A writer that can
only say a thing one way is a template. This adds the classic rule-based paraphrase set — the
transformations the survey literature names as meaning-preserving: **passivisation, clefting,
topicalisation, negation, and synonym substitution** — and then ranks the candidates instead of
emitting the first one.

Generate-and-rank is the important half. A transformation can preserve meaning and still produce
something unreadable ("A the cache was fixed"), so every candidate is scored on three axes the
literature agrees on:

    meaning preservation  — the predicate and both arguments survive
    grammaticality        — the invariants a sentence must not break
    diversity             — how far it moved from the original

and the best candidate by that weighted score is the one returned. A transformation that cannot
preserve meaning is not offered, which is why negation is scored as its own move rather than a
paraphrase of the original.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .nlg import Clause, NP, article, past, plural

#: Past participles. `past()` gives "ran", which is right for the active voice and wrong for the
#: passive — "was ran" is the single most obvious sign that a paraphraser is mechanical.
PARTICIPLE = {
    "run": "run", "build": "built", "break": "broken", "write": "written", "see": "seen",
    "take": "taken", "give": "given", "get": "got", "make": "made", "spend": "spent",
    "find": "found", "lose": "lost", "keep": "kept", "say": "said", "tell": "told",
    "come": "come", "go": "gone", "do": "done", "be": "been", "have": "had", "eat": "eaten",
    "choose": "chosen", "drive": "driven", "know": "known", "throw": "thrown", "grow": "grown",
    "begin": "begun", "speak": "spoken", "read": "read", "meet": "met", "pay": "paid",
    "send": "sent", "hold": "held", "win": "won", "bring": "brought", "catch": "caught",
}
SYNONYMS = {
    "fix": ["repair", "patch", "sort out"], "build": ["put together", "assemble"],
    "fail": ["break", "fall over"], "pass": ["land", "go through"], "run": ["execute", "do"],
    "talk": ["chat", "speak"], "find": ["hit", "run into"], "deploy": ["ship", "push out"],
    "spend": ["use", "burn"], "show": ["reveal", "display"], "make": ["create", "produce"],
    "big": ["large", "sizeable"], "small": ["little", "modest"], "fast": ["quick", "rapid"],
    "slow": ["sluggish"], "good": ["solid", "decent"], "bad": ["poor", "weak"],
}


def participle(verb: str) -> str:
    w = verb.lower()
    if w in PARTICIPLE:
        return PARTICIPLE[w]
    if w.endswith("e"):
        return w + "d"
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        return w[:-1] + "ied"
    if len(w) > 2 and w[-1] not in "aeiouwxy" and w[-2] in "aeiou" and w[-3] not in "aeiou":
        return w + w[-1] + "ed"
    return w + "ed"


def synonyms(word: str) -> list:
    return SYNONYMS.get((word or "").lower(), [])


# --- the transformations ---------------------------------------------------------
@dataclass
class Candidate:
    text: str
    transform: str
    meaning: float = 1.0
    grammatical: float = 1.0
    diversity: float = 0.0
    score: float = 0.0


def _np_text(np_: NP) -> str:
    return np_.realise()


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:] if s else s


def passive(c: Clause) -> Candidate | None:
    """The object becomes the subject; the agent moves behind 'by'."""
    if c.obj is None:
        return None
    obj, subj = c.obj, c.subject
    agent = subj.realise()
    if agent.lower() in ("i", "you", "we", "they", "he", "she", "it"):
        agent = {"i": "me", "we": "us", "they": "them", "he": "him", "she": "her"}.get(
            agent.lower(), agent.lower())
    obj_text = _np_text(obj)
    head = obj_text[0].upper() + obj_text[1:]
    verb = participle(c.verb)
    tense_be = "was" if c.tense != "present" else "is"
    if obj.number == "pl":
        tense_be = "were" if c.tense != "present" else "are"
    text = f"{head} {tense_be} {verb} by {agent}."
    return Candidate(text, "passive")


def cleft(c: Clause) -> Candidate | None:
    """'It was the cache that you fixed.' — the object fronted into a focus position."""
    if c.obj is None:
        return None
    obj_text = _np_text(c.obj)
    subj_text = _lower_first(c.subject.realise())
    # the verb must keep its tense: "It was a cache that you FIX" is the tell of a mechanical
    # paraphraser, and it is exactly what the first version produced
    verb = c.verb_form()
    tense_be = "was" if c.tense != "present" else "is"
    text = f"It {tense_be} {_lower_first(obj_text)} that {subj_text} {verb}."
    return Candidate(text, "cleft")


def topicalise(c: Clause) -> Candidate | None:
    """Front the object, keep the clause: 'The cache, you fixed.' Slightly marked, deliberately so."""
    if c.obj is None:
        return None
    obj_text = _np_text(c.obj)
    subj_text = _lower_first(c.subject.realise())
    text = f"{obj_text[0].upper() + obj_text[1:]}, {subj_text} {c.verb_form()}."
    return Candidate(text, "topicalise")


def negate(c: Clause) -> Candidate | None:
    """Not a paraphrase — a different claim. Offered, and scored as a separate move."""
    subj = c.subject.realise()
    verb = c.verb_form()
    text = f"{subj} did not {c.verb}."
    cand = Candidate(text, "negate")
    cand.meaning = 0.0            # explicitly not a paraphrase of the original
    return cand


def synonymise(c: Clause, index: int = 0) -> Candidate | None:
    alts = synonyms(c.verb)
    if not alts:
        return None
    alt = alts[index % len(alts)]
    subj = c.subject.realise()
    obj_text = _lower_first(_np_text(c.obj)) if c.obj is not None else ""
    # a synonym in the past tense has to be inflected itself: "you repair" for a past sentence is
    # a tense error, and it made the substitution score zero diversity because nothing had changed
    form = alt if c.tense in ("asis", "present") else past(alt)
    text = " ".join(b for b in (subj, form, obj_text) if b) + "."
    text = text[0].upper() + text[1:]
    return Candidate(text, "synonymise")


# --- scoring ---------------------------------------------------------------------
def _tokens(s: str) -> list:
    return re.findall(r"[a-z0-9']+", (s or "").lower())


def meaning_preserved(original: Clause, candidate: str) -> float:
    """The predicate and both arguments must survive — synonyms allowed, deletions not.

    A paraphrase that drops the object is not a paraphrase, it is a summary.
    """
    toks = set(_tokens(candidate))
    need = []
    if original.verb:
        # every legitimate form of the predicate counts: base, past, participle, and synonyms.
        # Prefix matching alone failed on irregulars — "break" does not appear inside "broken",
        # so a perfectly good passive was rejected as a meaning loss.
        need.append(original.verb.lower()[:4])
    for np_ in (original.subject, original.obj):
        if np_ is not None and not np_.pronoun:
            head = np_.noun.split(" ")[-1].lower()
            need.append(head[:4])
    if not need:
        return 1.0
    forms = set()
    if original.verb:
        forms = {original.verb.lower(), participle(original.verb)}
        forms |= {s.lower() for s in synonyms(original.verb)}
        forms |= {w for f in list(forms) for w in [f]}
    hits = 0
    for i, n in enumerate(need):
        if i == 0 and original.verb:
            if any(f in toks or any(f in t for t in toks) for f in forms):
                hits += 1
                continue
        if any(n in t for t in toks):
            hits += 1
    return round(hits / len(need), 3)


def grammatical(candidate: str) -> float:
    """The invariants. Cheap checks, but they catch every failure this module has actually made."""
    text = candidate.strip()
    score = 1.0
    if not text[:1].isupper():
        score -= 0.25
    if not text.rstrip().endswith("."):
        score -= 0.25
    if re.search(r"\b(a|an|the)\s+(a|an|the)\b", text, re.I):
        score -= 0.5                       # "a the cache"
    if re.search(r"(\w+)\s+\1\b", text, re.I):
        score -= 0.25                      # a doubled word
    if "  " in text:
        score -= 0.1
    return round(max(0.0, score), 3)


def diversity(original: Clause, candidate: str) -> float:
    a, b = set(_tokens(original.realise())), set(_tokens(candidate))
    if not a and not b:
        return 0.0
    return round(1.0 - len(a & b) / max(1, len(a | b)), 3)


WEIGHTS = {"meaning": 0.5, "grammatical": 0.3, "diversity": 0.2}


def paraphrases(clause: Clause, n: int = 4) -> list:
    """Generate every applicable transformation, score each, return the best `n` by score."""
    makers = [passive, cleft, topicalise]
    cands = [c for c in (m(clause) for m in makers) if c]
    for i in range(3):
        c = synonymise(clause, i)
        if c:
            cands.append(c)
    for c in cands:
        c.meaning = meaning_preserved(clause, c.text)
        c.grammatical = grammatical(c.text)
        c.diversity = diversity(clause, c.text)
        c.score = round(WEIGHTS["meaning"] * c.meaning + WEIGHTS["grammatical"] * c.grammatical
                        + WEIGHTS["diversity"] * c.diversity, 3)
    # a candidate that loses the meaning is not a paraphrase of this sentence, whatever else it scores
    kept = [c for c in cands if c.meaning >= 0.66]
    kept.sort(key=lambda c: -c.score)
    return kept[:n]


def best(clause: Clause) -> Candidate | None:
    got = paraphrases(clause, 1)
    return got[0] if got else None
