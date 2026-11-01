"""Paraphrase: transformations that keep the meaning, ranked on three axes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.nlg import Clause, NP
from ira_ai.paraphrase import (WEIGHTS, best, cleft, diversity, grammatical, meaning_preserved,
                               negate, participle, paraphrases, passive, synonymise, topicalise)


def _c(subj="you", verb="fix", obj="cache", tense="past"):
    return Clause(subject=NP(noun=subj, pronoun=subj, proper=True), verb=verb,
                  obj=NP(noun=obj), tense=tense)


def test_participle_is_not_the_past_tense():
    """'was ran' is the single most obvious sign of a mechanical paraphraser."""
    assert participle("run") == "run"
    assert participle("build") == "built"
    assert participle("break") == "broken"
    assert participle("write") == "written"
    assert participle("fix") == "fixed"


def test_passive_moves_the_object_and_keeps_the_agent():
    c = _c()
    out = passive(c).text
    assert out.lower().startswith("a cache"), out
    assert "by you" in out.lower(), out
    assert "fixed" in out, out


def test_passive_uses_the_object_pronoun():
    c = _c(subj="we", verb="build", obj="model")
    assert "by us" in passive(c).text.lower()


def test_cleft_keeps_the_tense():
    """'It was a cache that you FIX' was the first version's output."""
    c = _c()
    out = cleft(c).text
    assert out.startswith("It was"), out
    assert "that you fixed" in out.lower(), out


def test_topicalise_fronts_the_object():
    c = _c()
    out = topicalise(c).text
    assert out.lower().startswith("a cache"), out
    assert out.rstrip().endswith("."), out


def test_synonymise_uses_a_different_word_and_inflects_it():
    c = _c()
    out = synonymise(c, 0).text
    assert "fix" not in out.lower() or "repair" in out.lower(), out
    assert out[:1].isupper(), out


def test_negation_is_offered_but_scored_as_a_different_claim():
    c = _c()
    n = negate(c)
    assert n.meaning == 0.0, "negation is not a paraphrase of the original and must not claim to be"


def test_meaning_survives_every_offered_candidate():
    c = _c()
    for cand in paraphrases(c, 5):
        assert cand.meaning >= 0.66, (cand.transform, cand.text, cand.meaning)


def test_an_irregular_verb_is_not_read_as_a_meaning_loss():
    """'break' does not appear inside 'broken', so prefix matching rejected a perfect passive."""
    c = _c(subj="they", verb="break", obj="test")
    cands = paraphrases(c, 3)
    assert cands, "no candidates for an irregular verb"
    assert any("broken" in x.text for x in cands), [x.text for x in cands]


def test_grammaticality_catches_the_failures_this_module_made():
    assert grammatical("a the cache was fixed.") < 1.0
    assert grammatical("The cache was fixed") < 1.0
    assert grammatical("The cache was fixed.") == 1.0


def test_diversity_is_zero_for_an_identical_sentence():
    c = _c()
    assert diversity(c, c.realise()) == 0.0


def test_candidates_are_ranked_by_the_weighted_score():
    c = _c()
    got = paraphrases(c, 5)
    scores = [x.score for x in got]
    assert scores == sorted(scores, reverse=True), scores
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


def test_best_returns_one_candidate():
    c = _c()
    b = best(c)
    assert b is not None and b.text.endswith(".")


def test_every_candidate_is_a_full_sentence():
    for verb, obj in (("fix", "cache"), ("build", "model"), ("deploy", "service")):
        for cand in paraphrases(_c(verb=verb, obj=obj), 4):
            assert cand.text[:1].isupper(), cand.text
            assert cand.text.rstrip().endswith("."), cand.text
            assert "  " not in cand.text, cand.text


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
