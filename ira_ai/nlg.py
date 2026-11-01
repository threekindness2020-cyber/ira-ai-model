"""Writing, not quoting — a data-to-text generator built from first principles.

The wall this breaks: everything before it could *extract*. It could pick the sentences that carried a
session and quote them back. It could not write a sentence that was not already in the input.

The way through is the architecture that predates large language models and still beats them on
control: **document planning → microplanning → surface realisation**, the consensus pipeline of
Reiter & Dale, with the realisation engine's job (morphology, agreement, linearisation) done properly
rather than approximated. This is what SimpleNLG does for Java; this is that idea, written here.

    plan(content)      decide what to say, and in what order
    microplan(messages) choose words, referring expressions, and aggregation
    realise(clause)    build the syntax, inflect the morphology, linearise the string

Three things make the output *writing* rather than a template:

1. **Real morphology.** Plural nouns, third-person -s, past tense with a real irregular table, a/an
   chosen by sound not spelling, agreement driven by the subject's number.
2. **Referring expressions.** An entity is named in full the first time and pronominalised after —
   which is why the second sentence reads like prose and not like a list.
3. **Variation with memory.** Several lexicalisations per message, chosen without repeating one that
   was just used, so the same content does not produce the same sentence twice.

And it is measured: `novelty()` reports what fraction of the generated sentences appear *nowhere* in
the source. Quoting scores 0. Writing scores near 1.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

# --- morphology ----------------------------------------------------------------
IRREGULAR_PLURALS = {
    "child": "children", "person": "people", "man": "men", "woman": "women", "foot": "feet",
    "tooth": "teeth", "mouse": "mice", "goose": "geese", "day": "days", "run": "runs",
    "fix": "fixes", "session": "sessions", "episode": "episodes", "test": "tests",
}
IRREGULAR_PAST = {
    "be": "was", "have": "had", "do": "did", "go": "went", "make": "made", "take": "took",
    "come": "came", "see": "saw", "think": "thought", "build": "built", "run": "ran",
    "write": "wrote", "break": "broke", "keep": "kept", "lose": "lost", "find": "found",
    "get": "got", "spend": "spent", "send": "sent", "sit": "sat", "stand": "stood",
    "tell": "told", "say": "said", "leave": "left", "feel": "felt", "meet": "met",
    "pay": "paid", "read": "read", "hold": "held", "win": "won", "begin": "began",
    "bring": "brought", "catch": "caught", "teach": "taught", "fight": "fought",
}
THIRD_PERSON_IRREGULAR = {"be": "is", "have": "has", "do": "does", "go": "goes"}
VOWELS = "aeiou"


def plural(noun: str) -> str:
    w = noun.lower()
    if w in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[w]
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and len(w) > 1 and w[-2] not in VOWELS:
        return w[:-1] + "ies"
    return w + "s"


def past(verb: str) -> str:
    w = verb.lower()
    if w in IRREGULAR_PAST:
        return IRREGULAR_PAST[w]
    if w.endswith("e"):
        return w + "d"
    if w.endswith("y") and len(w) > 1:
        return w[:-1] + "ied" if w[-2] not in VOWELS else w + "ed"   # study->studied, deploy->deployed
    # Consonant doubling is for CVC endings only, and never for w, x or y: "fix" -> "fixed", not
    # "fixxed", and "play" -> "played", not "playyed". Getting this wrong is the most visible
    # morphological bug there is, because it looks like a typo rather than an error.
    if (len(w) > 2 and w[-1] not in VOWELS and w[-1] not in "wxy"
            and w[-2] in VOWELS and w[-3] not in VOWELS):
        return w + w[-1] + "ed"          # stop -> stopped
    return w + "ed"


def third_person(verb: str) -> str:
    w = verb.lower()
    if w in THIRD_PERSON_IRREGULAR:
        return THIRD_PERSON_IRREGULAR[w]
    if w.endswith(("s", "x", "z", "ch", "sh", "o")):
        return w + "es"
    if w.endswith("y") and len(w) > 1 and w[-2] not in VOWELS:
        return w[:-1] + "ies"
    return w + "s"


def article(word: str) -> str:
    """'an' by SOUND, not spelling: an hour, a university, an MRI."""
    w = word.strip().lower()
    if not w:
        return "a"
    if w[0] in VOWELS:
        if w.startswith(("uni", "use", "usu", "eu", "one", "once")):
            return "a"
        return "an"
    if w.startswith(("hour", "honest", "honour", "honor", "heir")):
        return "an"
    return "a"


# --- syntax --------------------------------------------------------------------
@dataclass
class NP:
    """A noun phrase: determiner, modifiers, head. `ref` tracks first mention."""
    noun: str
    det: str = ""
    adjs: list = field(default_factory=list)
    number: str = "sg"                    # sg | pl
    pronoun: str = ""                     # if set, the phrase is just this pronoun
    proper: bool = False                  # names take no article

    def realise(self) -> str:
        if self.pronoun:
            return "I" if self.pronoun.lower() == "i" else self.pronoun
        head = self.noun if self.number == "sg" else plural(self.noun)
        bits = []
        has_det = head.split(" ")[0].lower() in ("the", "a", "an", "this", "that", "my", "your", "our")
        if not self.proper and not has_det:
            det = self.det or ("the" if self.number == "pl" else article(" ".join(self.adjs + [head])))
            bits.append(det)
        bits.extend(self.adjs)
        bits.append(head)
        out = " ".join(b for b in bits if b)
        return out[0].upper() + out[1:] if out else out


@dataclass
class Clause:
    """Subject + verb + optional object and adjuncts, with agreement computed, not guessed."""
    subject: NP
    verb: str
    tense: str = "past"                   # past | present
    obj: NP | None = None
    adjuncts: list = field(default_factory=list)   # prepositional / adverbial strings
    negated: bool = False
    connector: str = ""                   # "and", "but", "so" — set when aggregated

    def verb_form(self) -> str:
        """Agreement is computed from the subject, not guessed: a plural or first/second-person
        subject takes the bare verb, anything else takes the third-person form.

        `tense="asis"` means the verb arrived already inflected from the source. Re-inflecting it is
        how "fixed" became "fixedded" — the first run of this module produced exactly that.
        """
        if self.tense == "asis":
            return self.verb
        if self.tense == "past":
            return past(self.verb)
        plural_subject = (self.subject.number == "pl"
                          or self.subject.pronoun in ("i", "you", "we", "they"))
        return self.verb if plural_subject else third_person(self.verb)

    def realise(self) -> str:
        subj = self.subject.realise()
        v = self.verb_form()
        bits = [self.connector, subj, "not" if self.negated else "", v]
        if self.obj is not None:
            bits.append(self.obj.realise().lower() if not self.obj.proper else self.obj.realise())
        bits.extend(self.adjuncts)
        text = " ".join(b for b in bits if b)
        text = re.sub(r"\s+", " ", text).strip()
        return text[0].upper() + text[1:] + "."


# --- microplanning --------------------------------------------------------------
LEXICON = {
    "fix": ["fix", "repair", "sort out", "patch"],
    "build": ["build", "put together", "assemble"],
    "run": ["run", "do", "work through"],
    "fail": ["fail", "fall over", "break"],
    "pass": ["pass", "go through", "land"],
    "talk": ["talk", "chat", "speak"],
    "spend": ["spend", "use", "burn"],
    "find": ["find", "hit", "run into"],
    "deploy": ["deploy", "ship", "push out"],
}


def lexicalise(verb: str, used: set | None = None, rng: random.Random | None = None) -> str:
    """Pick a realisation of a verb, avoiding one already used in this text."""
    options = LEXICON.get(verb, [verb])
    used = used if used is not None else set()
    fresh = [o for o in options if o not in used]
    pick = (fresh or options)[(rng or random).randrange(len(fresh or options))]
    used.add(pick)
    return pick


@dataclass
class Message:
    """One thing to say: a predicate over entities, before any words are chosen."""
    kind: str = "event"           # event | state | feeling
    subject: str = "you"
    verb: str = ""
    obj: str = ""
    when: str = ""
    weight: float = 0.5
    detail: str = ""
    verb_asis: bool = False       # the verb came from the source already inflected — do not re-inflect
    adjunct: str = ""             # a trailing phrase: "like grief", "on Tuesday"


def _np(entity: str, first: bool, number: str = "sg") -> NP:
    if entity.lower() in ("you", "i", "we", "they", "he", "she", "it"):
        return NP(noun=entity, pronoun=entity.lower() if not first else entity,
                  proper=True, number="pl" if entity.lower() in ("you", "we", "they") else "sg")
    proper = entity[:1].isupper()
    return NP(noun=entity, proper=proper, number=number)


class Realiser:
    """Turns messages into prose. Deterministic given a seed; varied across seeds."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.used_verbs: set = set()
        self.named: set = set()

    def _refer(self, entity: str) -> NP:
        first = entity.lower() not in self.named
        self.named.add(entity.lower())
        np = _np(entity, first)
        if not first and entity.lower() not in ("you", "i", "we", "they"):
            np.pronoun = "it" if np.number == "sg" else "they"
        return np

    def clause(self, m: Message) -> Clause:
        verb = m.verb if m.verb_asis else lexicalise(m.verb or "happen", self.used_verbs, self.rng)
        subj = self._refer(m.subject)
        obj = None
        if m.obj:
            obj = _np(m.obj, m.obj.lower() not in self.named)
            self.named.add(m.obj.lower())
        adj = [a for a in (m.when, m.adjunct) if a]
        return Clause(subject=subj, verb=(m.verb if m.verb_asis else verb),
                      tense=("asis" if m.verb_asis else "past"), obj=obj, adjuncts=adj)

    def realise_message(self, m: Message) -> str:
        return self.clause(m).realise()

    def paraphrase(self, m: Message, n: int = 3) -> list:
        """The same message, said other ways — transformations generated, then ranked."""
        from .paraphrase import paraphrases
        return paraphrases(self.clause(m), n)

    def realise_all(self, messages: list, aggregate: bool = True) -> str:
        """Plan, then write. Adjacent short clauses are joined so the text is prose, not a list."""
        messages = sorted(messages, key=lambda m: -m.weight)
        out, buffer = [], []
        for m in messages:
            buffer.append(m)
            if len(buffer) == 2 and aggregate:
                out.append(self._aggregate(buffer))
                buffer = []
        if buffer:
            out.extend(self.realise_message(m) for m in buffer)
        return " ".join(out)

    def _aggregate(self, pair: list) -> str:
        a, b = (self.clause(m) for m in pair)
        first = a.realise().rstrip(".")
        second = b.realise().rstrip(".")
        # drop the repeated subject in the second clause — that is what makes it read as one sentence
        subj = b.subject.realise()
        if second.startswith(subj):
            second = second[len(subj):].strip()
        joiner = "and" if a.negated == b.negated else "but"
        second = second[0].lower() + second[1:] if second else second
        return f"{first}, {joiner} {second}."


# --- document planning ----------------------------------------------------------
def messages_from_episode(ep, limit: int = 4) -> list:
    """Content selection: what this day is worth saying about, ordered by weight."""
    msgs = []
    text = getattr(ep, "summary", "") or ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        s = sent.strip().rstrip(".")
        if len(s) < 12:
            continue
        m = re.match(r"^(i|we|you|they|he|she)\s+(\w+)\s*(.*)$", s, re.I)
        if not m:
            # No subject-verb pattern means no message. Inventing one would be fabrication dressed
            # as generation, which is worse than saying less.
            continue
        subject, verb, rest = m.group(1).lower(), m.group(2), m.group(3).strip()
        msgs.append(Message(kind="event", subject=subject, verb=verb, verb_asis=True,
                            adjunct=rest,
                            weight=0.5 + (0.3 if getattr(ep, "peak_intensity", 0) > 0.5 else 0)))
        if len(msgs) >= limit:
            break
    peak = getattr(ep, "peak", {}) or {}
    if peak.get("emotion") and peak.get("intensity", 0) >= 0.5:
        # a feeling is said, not conjugated: "the day felt like grief" reads; "it was" does not
        msgs.append(Message(kind="feeling", subject="the day", verb="feel", weight=0.9,
                            adjunct=f"like {peak['emotion']}"))
    return msgs


def narrate(episodes: list, seed: int = 0, aggregate: bool = True) -> str:
    """The whole pipeline over a list of episodes, oldest first: plan, microplan, realise."""
    r = Realiser(seed)
    lines = []
    for ep in episodes:
        msgs = messages_from_episode(ep)
        if not msgs:
            continue
        body = r.realise_all(msgs, aggregate=aggregate)
        day = getattr(ep, "day", "")
        lines.append(f"{day}: {body}" if day else body)
    return "\n".join(lines)


# --- the measurement ------------------------------------------------------------
def novelty(generated: str, source: str) -> float:
    """Fraction of generated sentences that appear NOWHERE in the source.

    This is the number that separates writing from quoting: an extractive summary scores 0.0 here by
    construction, because every sentence it emits was copied.
    """
    gen = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", generated or "") if s.strip()]
    if not gen:
        return 0.0
    src = (source or "").lower()
    fresh = sum(1 for s in gen if s.rstrip(".!?") not in src)
    return round(fresh / len(gen), 4)
