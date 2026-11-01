"""Invention: new propositions, always labelled, always falsifiable, never asserted as fact."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.invent import (Facet, Hypothesis, blend, facets_from, groundedness_of, invent, invert,
                           novelty_of, relate, sensibility_of, transfer)
from ira_ai.world import World

CORPUS = ("ira-ai-model rebuild he likes tea Aryan he works late at night tax tool rebuild "
          "he prefers dark mode")


def _world():
    w = World()
    w.observe("project", "ira-ai-model rebuild")
    w.observe("preference", "he likes tea")
    w.observe("person:name", "Aryan")
    w.observe("habit", "he works late at night")
    w.observe("project:second", "tax tool rebuild")
    w.observe("preference:two", "he prefers dark mode")
    return w


def test_the_predicate_comes_from_the_sentence_not_the_key():
    """The first version used the belief key as the predicate and produced 'the project of fact'."""
    facets = facets_from(_world().beliefs)
    preds = {f.predicate for f in facets}
    assert "likes" in preds or "works" in preds or "prefers" in preds, preds
    assert not any(":" in p for p in preds), preds


def test_novelty_is_zero_for_something_already_recorded():
    assert novelty_of("he likes tea", CORPUS) == 0.0


def test_novelty_is_high_for_something_new():
    assert novelty_of("caches and resumes may share a mechanism", CORPUS) > 0.5


def test_groundedness_falls_when_the_words_are_not_recorded():
    assert groundedness_of("he likes tea", CORPUS) == 1.0
    assert groundedness_of("quantum bananas resemble orchestral onions", CORPUS) < 0.2


def test_every_hypothesis_is_labelled_unverified():
    """There is no code path that emits a generated claim as fact, and this is the test for it."""
    for h in invent(_world().beliefs, CORPUS, limit=5, min_score=0.3):
        assert "hypothesis, unverified" in h.as_text()
        assert isinstance(h, Hypothesis)


def test_every_hypothesis_carries_a_falsifier():
    for h in invent(_world().beliefs, CORPUS, limit=5, min_score=0.3):
        assert h.falsifier and "find" in h.falsifier.lower(), h.falsifier


def test_an_ungrounded_invention_is_discarded_however_novel():
    """Novelty and groundedness are in tension on purpose: an entirely novel claim is usually
    nonsense, an entirely grounded one is usually not new."""
    for h in invent(_world().beliefs, CORPUS, limit=10, min_score=0.0):
        assert h.groundedness >= 0.5, (h.text, h.groundedness)


def test_relate_needs_no_shared_predicate_only_a_shared_category():
    a = Facet("he", "works", "late at night", "habit")
    b = Facet("he", "prefers", "dark mode", "preference:two")
    out = relate([a, b])
    assert out and "may share a mechanism" in out[0][0]


def test_transfer_needs_a_shared_predicate():
    a = Facet("he", "likes", "tea", "p1")
    b = Facet("she", "likes", "coffee", "p2")
    c = Facet("he", "works", "late", "h1")
    assert transfer([a, b])
    assert not transfer([a, c])


def test_blend_refuses_two_things_that_are_already_the_same():
    a = Facet("a", "likes", "green tea", "x")
    b = Facet("b", "likes", "green tea", "y")
    assert not blend([a, b])


def test_invert_produces_a_question_not_a_claim():
    out = invert([Facet("he", "works", "late at night", "habit")])
    assert out and "untested" in out[0][0]


def test_sensibility_penalises_a_self_recombination():
    a = Facet("he", "likes", "tea", "x")
    assert sensibility_of(a, a, "tea and tea may share a mechanism") < 0.6


def test_too_few_relations_produces_nothing_rather_than_noise():
    """With one belief and no corpus there is nothing to recombine, and the honest output is empty —
    not a sentence assembled from a single fact."""
    w = World()
    w.observe("preference", "he likes tea")
    assert invent(w.beliefs, "", limit=5) == []


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run_all())
