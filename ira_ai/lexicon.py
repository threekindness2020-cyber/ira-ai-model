"""A lexicon that grows from what she reads, instead of a dictionary in a file.

The limit this removes: *"its vocabulary is the lexicon in the file."* A writer with a hand-written
word list can only ever say what its author thought of. The classic answer — and it still works — is
to **induce** word classes from a raw corpus using two cheap signals that need no annotation:

  * **distributional** — the word before it. A word after "the" is a noun; after "to" or a modal it
    is a verb; after "very" it is an adjective. Weak on its own, and wrong on its own.
  * **morphological** — the word's own ending. "-tion" is a noun, "-ing" a verb or a gerund, "-ous"
    an adjective. Also weak alone, and useless for short words.

Combined and then **generalised by ending**, the pair gives a guesser for words never seen before —
which is the whole point: a word she has not met is the case that matters.

This is the rule-induction approach from the unknown-word literature (Mikheev; Clark), rebuilt here:
learn from the corpus, generalise through suffixes, cascade from the most reliable rule to the least,
and **measure the accuracy on held-out words** rather than claiming coverage.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her",
               "our", "their", "its", "some", "any", "every", "no", "another", "each"}
MODALS = {"to", "can", "will", "would", "should", "could", "may", "might", "must", "did", "does",
          "do", "shall", "cannot", "won't", "don't", "didn't", "doesn't"}
#: An auxiliary is followed by a participle, not by a noun: "the cache WAS REBUILT". Without this cue
#: "rebuilt" was classified as a noun on the first run, because nothing else in the window said verb.
AUXILIARIES = {"was", "were", "is", "are", "been", "be", "being", "had", "has", "have"}
ADVERBIAL = {"very", "more", "most", "really", "quite", "too", "so", "extremely", "fairly",
             "rather", "less", "least"}
PREPOSITIONS = {"in", "on", "at", "for", "with", "from", "by", "of", "about", "into", "over",
                "under", "after", "before", "through", "during"}

#: Suffix priors. Not the whole story — the corpus outvotes them — but they are what lets the guesser
#: handle a word it has never seen, which is the only case that matters.
SUFFIX_PRIORS = {
    "tion": "noun", "sion": "noun", "ment": "noun", "ness": "noun", "ity": "noun", "ance": "noun",
    "ence": "noun", "ship": "noun", "hood": "noun", "ism": "noun", "ist": "noun", "er": "noun",
    "or": "noun", "ing": "verb", "ed": "verb", "ise": "verb", "ize": "verb", "ify": "verb",
    "ate": "verb", "ous": "adj", "ful": "adj", "less": "adj", "able": "adj", "ible": "adj",
    "ive": "adj", "al": "adj", "ic": "adj", "ish": "adj", "ary": "adj", "ly": "adv",
}

WORD = re.compile(r"[a-z][a-z'’-]*")


def _suffixes(word: str, max_len: int = 5) -> list:
    return [word[-n:] for n in range(1, min(max_len, len(word) - 1) + 1)]


@dataclass
class Entry:
    word: str
    pos: str
    confidence: float
    votes: dict = field(default_factory=dict)
    seen: int = 0
    source: str = "distributional"     # distributional | suffix


class Lexicon:
    """Word classes induced from a corpus, with a suffix-based guesser for unseen words."""

    def __init__(self):
        self.entries: dict = {}
        self.ending: dict = defaultdict(Counter)     # ending -> Counter(pos)
        self.learned_from: int = 0

    # -- learning ------------------------------------------------------------
    def learn(self, text: str) -> "Lexicon":
        tokens = WORD.findall((text or "").lower())
        self.learned_from = len(tokens)
        votes = defaultdict(Counter)
        for i, w in enumerate(tokens):
            prev = tokens[i - 1] if i else ""
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if prev in DETERMINERS:
                votes[w]["noun"] += 2
            if prev in MODALS or prev in AUXILIARIES:
                votes[w]["verb"] += 2
            if prev in ADVERBIAL:
                votes[w]["adj"] += 2
            if prev in PREPOSITIONS:
                votes[w]["noun"] += 1
            if w.endswith("ing"):
                votes[w]["verb"] += 1
            if w.endswith("ed"):
                votes[w]["verb"] += 1
            if w.endswith("ly"):
                votes[w]["adv"] += 1
            if nxt in ("is", "was", "are", "were"):
                votes[w]["noun"] += 1
        for w, c in votes.items():
            total = sum(c.values())
            pos, n = c.most_common(1)[0]
            self.entries[w] = Entry(w, pos, round(n / total, 3), dict(c), total)
            for suf in _suffixes(w):
                self.ending[suf][pos] += 1
        return self

    # -- lookup --------------------------------------------------------------
    def pos_of(self, word: str) -> str:
        """Longest matching ending wins. Shortest-first was the first version's bug: every word
        ending in -y matched the 1-character ending "y" (mostly nouns) before "-ally" or "-ly"
        ever got a look, so "randomly" came back a noun."""
        w = (word or "").lower()
        if w in self.entries:
            return self.entries[w].pos
        for suf in reversed(_suffixes(w)):
            c = self.ending.get(suf)
            if c and sum(c.values()) >= 3:
                return c.most_common(1)[0][0]
        for suf in reversed(_suffixes(w)):
            if suf in SUFFIX_PRIORS:
                return SUFFIX_PRIORS[suf]
        return "noun"

    def confidence(self, word: str) -> float:
        w = (word or "").lower()
        if w in self.entries:
            return self.entries[w].confidence
        for suf in reversed(_suffixes(w)):
            c = self.ending.get(suf)
            if c and sum(c.values()) >= 3:
                total = sum(c.values())
                return round(c.most_common(1)[0][1] / total, 3)
        return 0.25

    def known(self, word: str) -> bool:
        return (word or "").lower() in self.entries

    def by_pos(self, pos: str, limit: int = 40) -> list:
        items = [e for e in self.entries.values() if e.pos == pos]
        items.sort(key=lambda e: (-e.confidence, -e.seen))
        return [e.word for e in items[:limit]]

    # -- the measurement -----------------------------------------------------
    def evaluate(self, text: str, holdout: float = 0.2, seed: int = 0) -> dict:
        """Train on part of the corpus, then score the guesser on words it never saw.

        A guesser that is only scored on words it has memorised is not a guesser. This holds out a
        fifth of the vocabulary, deletes it from the lexicon, and reports how often the SUFFIX rules
        recover the right class — the number that says whether a new word can be handled.
        """
        import random
        tokens = WORD.findall((text or "").lower())
        vocab = sorted(set(tokens))
        if len(vocab) < 50:
            return {"vocab": len(vocab), "accuracy": 0.0, "tested": 0}
        rng = random.Random(seed)
        held = set(rng.sample(vocab, max(1, int(len(vocab) * holdout))))
        train_text = " ".join(t for t in tokens if t not in held)
        probe = Lexicon().learn(train_text)
        # the gold label comes from the FULL lexicon, so the held-out words have a reference
        gold = Lexicon().learn(text).entries
        hits = tested = 0
        for w in held:
            if w not in gold or gold[w].confidence < 0.5:
                continue
            tested += 1
            hits += int(probe.pos_of(w) == gold[w].pos)
        return {"vocab": len(vocab), "tested": tested,
                "accuracy": round(hits / tested, 4) if tested else 0.0}

    def stats(self) -> dict:
        counts = Counter(e.pos for e in self.entries.values())
        return {"words": len(self.entries), "tokens_seen": self.learned_from,
                "by_pos": dict(counts),
                "endings": len(self.ending)}
