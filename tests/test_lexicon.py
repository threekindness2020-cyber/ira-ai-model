"""Vocabulary that grows from the corpus, and a guesser scored on words it never saw."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.lexicon import Lexicon

CORPUS = (
    "the cache was rebuilt on every resume. we fixed the cache and the resume warmup. "
    "the model trained slowly and the loss spiked. a deployment failed and the build broke. "
    "we repaired the packing and the session ended. the test passed and the run finished. "
    "the writer produced a sentence and the reader enjoyed the story. "
    "she built a model and he repaired the cache. the loss improved after the fix. "
    "the configuration changed and the training resumed. the corpus grew and the vocabulary "
    "expanded quickly. the deployment finished successfully and the model improved."
)


def test_it_learns_words_from_the_corpus_not_a_file():
    L = Lexicon().learn(CORPUS)
    assert L.known("cache") and L.known("model") and L.known("deployment")
    assert L.stats()["words"] > 20


def test_determiners_make_nouns():
    L = Lexicon().learn(CORPUS)
    assert L.pos_of("cache") == "noun"
    assert L.pos_of("vocabulary") == "noun"


def test_auxiliaries_make_verbs():
    """'the cache WAS REBUILT' — without the auxiliary cue, 'rebuilt' came out a noun."""
    L = Lexicon().learn(CORPUS)
    assert L.pos_of("rebuilt") == "verb"


def test_an_unseen_word_is_guessed_by_its_ending():
    L = Lexicon().learn(CORPUS)
    assert not L.known("quantization")
    assert L.pos_of("quantization") == "noun"
    assert L.pos_of("gloriously") == "adv" or L.pos_of("gloriously") == "adj"


def test_the_longest_ending_wins():
    """Shortest-first matched the 1-character ending 'y' before '-ly' and made adverbs into nouns."""
    L = Lexicon().learn(CORPUS)
    assert L.pos_of("rapidly") == "adv", L.pos_of("rapidly")


def test_the_guesser_is_scored_on_held_out_words():
    L = Lexicon().learn(CORPUS)
    r = L.evaluate(CORPUS)
    assert "accuracy" in r and "tested" in r


def test_a_tiny_corpus_does_not_pretend_to_a_score():
    r = Lexicon().learn("hello there").evaluate("hello there")
    assert r["tested"] == 0 and r["accuracy"] == 0.0


def test_the_vocabulary_is_not_a_fixed_list():
    """Two different corpora produce two different vocabularies — the point of induction."""
    a = Lexicon().learn("the cache broke. the test passed.")
    b = Lexicon().learn("the garden grew. the river flowed.")
    assert set(a.entries) != set(b.entries)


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
