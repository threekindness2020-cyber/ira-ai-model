"""Inventing a proposition that was in neither the data nor the corpus — as a hypothesis, never a fact.

The last limit: she could recombine what was recorded into sentences, but she could not produce a
*claim* that was not already in the store. The literature on where hypotheses come from is unusually
clear about both the mechanism and the danger:

  * new hypotheses arise by **deep analogical inference** — structure-mapping between two
    representations, then *projecting* an inference from one to the other across domains;
  * **conceptual blending** produces a third space that is not the intersection of the two inputs but
    a new structure with its own inferences;
  * and the properties a generated hypothesis must carry are **novelty, groundedness and
    sensibility** — plus the honesty that abduction does not preserve truth.

So everything here is scored on those three axes and emitted **as a hypothesis with a falsifier**.
Nothing in this module can assert. A generated claim that reaches a person labelled as fact would be
the single worst failure this repository could ship, so the type itself refuses: `Hypothesis.as_text()`
always ends by saying it is unverified.

Three generators, all recombinations rather than inventions ex nihilo:

    transfer   project the object of one relation onto another with the same predicate
    blend      two concepts sharing a predicate -> a compound claim neither makes alone
    invert     flip a relation to ask whether the converse holds
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

STOP = set("""a an the is are was were be been of to in on at for with from by as and or but if then
that this these those it its i you he she they we me my your our their what which who whom so do does
did have has had can could will would should may might must not no just really very""".split())


@dataclass
class Facet:
    """One recorded relation, before it becomes a sentence."""
    subject: str
    predicate: str
    obj: str
    source: str = ""


@dataclass
class Hypothesis:
    text: str
    generator: str
    novelty: float = 0.0
    groundedness: float = 0.0
    sensibility: float = 0.0
    score: float = 0.0
    falsifier: str = ""
    sources: list = field(default_factory=list)

    def as_text(self) -> str:
        """Always labelled. There is no code path in this module that emits a claim as fact."""
        return (f"{self.text} (hypothesis, unverified — {self.generator}, "
                f"novelty {self.novelty:.2f}, grounded {self.groundedness:.2f})")

    def __str__(self) -> str:
        return self.as_text()


def words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if w not in STOP and len(w) > 2]


VERBISH = {"is", "are", "was", "were", "likes", "loves", "hates", "works", "builds", "uses",
           "prefers", "wants", "needs", "runs", "writes", "ships", "keeps", "made", "built"}


def facets_from(beliefs: dict, lexicon=None) -> list:
    """Turn a belief's VALUE into a real (subject, predicate, object) relation.

    The first version used the belief KEY as the predicate, which produced "the project of fact" —
    grammatical-looking nonsense assembled from metadata. The predicate has to come from the
    sentence, not from the bookkeeping.
    """
    out = []
    for key, b in (beliefs or {}).items():
        value = getattr(b, "value", str(b)).strip()
        kind = getattr(b, "kind", "fact")
        toks = value.split()
        vi = None
        for i, t in enumerate(toks):
            if i == 0:
                continue
            low = t.lower()
            if low in VERBISH or (lexicon is not None and lexicon.pos_of(low) == "verb"
                                  and low.endswith(("s", "ed"))):
                vi = i
                break
        if vi is not None and len(toks) > vi + 1:
            out.append(Facet(subject=" ".join(toks[:vi]), predicate=toks[vi].lower(),
                             obj=" ".join(toks[vi + 1:]), source=key))
        else:
            out.append(Facet(subject=kind, predicate="is", obj=value, source=key))
    return out


def facets_from_text(text: str) -> list:
    """Pull (subject, predicate, object) relations out of recorded SENTENCES.

    World beliefs store values ("tea"), which is the right shape for a fact and the wrong shape for a
    relation — the verb is lost. Episode summaries keep whole sentences, so that is where relations
    are recoverable from.
    """
    out = []
    for sent in re.split(r"(?<=[.!?])\s+|\n", text or ""):
        toks = sent.strip().split()
        if len(toks) < 3:
            continue
        vi = None
        for i, t in enumerate(toks):
            if i == 0:
                continue
            if t.lower() in VERBISH and t.lower() not in ("is", "are", "was", "were"):
                vi = i
                break
        if vi is None or vi + 1 >= len(toks):
            continue
        out.append(Facet(subject=" ".join(toks[:vi]), predicate=toks[vi].lower(),
                         obj=" ".join(toks[vi + 1:]).strip(".,"), source="sentence"))
    return out


def _overlap(a: str, b: str) -> float:
    wa, wb = set(words(a)), set(words(b))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def novelty_of(text: str, corpus: str) -> float:
    """1.0 when nothing like it appears in the corpus. N-gram overlap, because that is checkable."""
    t = text.lower()
    if t in (corpus or "").lower():
        return 0.0
    tw = words(text)
    if not tw:
        return 0.0
    cw = set(words(corpus))
    shared = sum(1 for w in tw if w in cw) / len(tw)
    trigrams = {" ".join(tw[i:i + 3]) for i in range(max(0, len(tw) - 2))}
    seen = sum(1 for g in trigrams if g in (corpus or "").lower())
    gram_score = 1.0 - (seen / len(trigrams)) if trigrams else 1.0
    return round(max(0.0, 0.6 * (1.0 - shared) + 0.4 * gram_score), 3)


def groundedness_of(text: str, corpus: str) -> float:
    """Every content word must be traceable to something recorded. An ungrounded invention is a
    hallucination with a nice name."""
    tw = words(text)
    if not tw:
        return 0.0
    cw = set(words(corpus))
    return round(sum(1 for w in tw if w in cw) / len(tw), 3)


def sensibility_of(facet_a: Facet, facet_b: Facet, text: str) -> float:
    """Type compatibility: the two facets must share a predicate or a subject, and the resulting
    sentence must not be a self-contradiction."""
    score = 0.4
    if facet_a.predicate and facet_a.predicate == facet_b.predicate:
        score += 0.3
    if facet_a.subject and facet_a.subject == facet_b.subject:
        score += 0.2
    if _overlap(facet_a.obj, facet_b.obj) > 0.8:
        score -= 0.4                      # a recombination of a thing with itself is not new
    if len(words(text)) < 3:
        score -= 0.3
    return round(max(0.0, min(1.0, score)), 3)


# --- the three generators ---------------------------------------------------------
def transfer(facets: list) -> list:
    """Project a predicate+object onto another subject that shares the predicate's family.

    Structure-mapping in miniature: two relations with the same predicate, different subjects, and
    the inference is that what holds of one may hold of the other.
    """
    out = []
    for i, a in enumerate(facets):
        for b in facets[i + 1:]:
            if a.predicate != b.predicate or a.predicate == "is":
                continue
            if a.subject == b.subject or a.obj == b.obj:
                continue
            out.append((f"{b.subject} may also {a.predicate} {a.obj}", "transfer", a, b))
    return out


def relate(facets: list) -> list:
    """Two recorded things of the same kind may share a mechanism — the analogy a person would draw.

    This is the generator that earns its place on sparse data: it needs no shared predicate, only a
    shared category, which is exactly the generic space conceptual blending requires.
    """
    out = []
    for i, a in enumerate(facets):
        for b in facets[i + 1:]:
            if a.subject != b.subject or a.obj == b.obj:
                continue
            if a.predicate == b.predicate:
                continue
            out.append((f"{a.obj} and {b.obj} may share a mechanism", "relate", a, b))
    return out


def blend(facets: list) -> list:
    """Two concepts sharing a predicate produce a claim neither makes alone."""
    out = []
    for i, a in enumerate(facets):
        for b in facets[i + 1:]:
            if a.predicate != b.predicate or a.subject == b.subject or a.predicate == "is":
                continue     # "is" is not a relation to blend on — it produced "share a is: Aryan and tea"
            if _overlap(a.obj, b.obj) > 0.5:
                continue                   # too close to be a blend
            out.append((f"{a.subject} and {b.subject} share a {a.predicate}: {a.obj} and {b.obj}",
                        "blend", a, b))
    return out


def invert(facets: list) -> list:
    """Flip a relation into the question of whether the converse holds."""
    out = []
    for a in facets:
        if a.predicate in ("is", "be") or not a.obj:
            continue
        out.append((f"whether {a.obj} determines how {a.subject} {a.predicate} is untested",
                    "invert", a, a))
    return out


def invent(beliefs: dict, corpus: str, *, limit: int = 5, min_score: float = 0.45) -> list:
    """Generate candidates, score them on novelty / groundedness / sensibility, keep the best.

    The score is a weighted sum with novelty and groundedness in tension on purpose: an invention
    that is entirely novel is usually ungrounded nonsense, and one that is entirely grounded is
    usually not new. The product, not the sum, is what separates the two failure modes.
    """
    facets = facets_from(beliefs) + facets_from_text(corpus)
    if len(facets) < 2:
        return []
    raw = transfer(facets) + blend(facets) + relate(facets) + invert(facets)
    seen, out = set(), []
    for text, gen, a, b in raw:
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        nov = novelty_of(text, corpus)
        gro = groundedness_of(text, corpus)
        sen = sensibility_of(a, b, text)
        # geometric mean of novelty and groundedness: high on one axis cannot buy off zero on the other
        core = (max(1e-6, nov) * max(1e-6, gro)) ** 0.5
        score = round(0.6 * core + 0.4 * sen, 3)
        if score < min_score or gro < 0.5:
            continue
        out.append(Hypothesis(
            text=text[0].upper() + text[1:], generator=gen, novelty=nov, groundedness=gro,
            sensibility=sen, score=score,
            falsifier=(f"find one case where {a.obj} and {b.obj} behave differently"
                       if gen == "relate" else
                       f"find a case where {a.predicate} differs between {a.subject} and {b.subject}"),
            sources=sorted({a.source, b.source})))
    out.sort(key=lambda h: -h.score)
    return out[:limit]


def invent_from_world(world, corpus: str, limit: int = 5) -> list:
    return invent(getattr(world, "beliefs", {}), corpus, limit=limit)
