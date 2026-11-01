"""Writing rather than quoting: morphology, agreement, and a novelty number that proves it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.nlg import (Clause, Message, NP, Realiser, article, narrate, novelty, past, plural,
                        third_person)
from ira_ai.summarize import summarise

SOURCE = ("we fixed the packing cache. i was devastated about the launch. the loss spiked.")


class Ep:
    def __init__(self, day, summary, peak):
        self.day, self.summary, self.peak = day, summary, peak

    @property
    def peak_intensity(self):
        return self.peak.get("intensity", 0.0)


# --- morphology ------------------------------------------------------------------
def test_plural_regular_and_irregular():
    assert plural("cache") == "caches"
    assert plural("day") == "days"
    assert plural("child") == "children"
    assert plural("fix") == "fixes"
    assert plural("study") == "studies"


def test_past_does_not_double_the_wrong_consonant():
    """'fixxed' and 'playyed' are the most visible morphological bug there is: they read as typos."""
    assert past("fix") == "fixed"
    assert past("play") == "played"
    assert past("deploy") == "deployed"
    assert past("stop") == "stopped"
    assert past("study") == "studied"


def test_past_irregulars():
    for base, form in (("build", "built"), ("run", "ran"), ("spend", "spent"), ("break", "broke")):
        assert past(base) == form, (base, past(base))


def test_third_person():
    assert third_person("fix") == "fixes"
    assert third_person("go") == "goes"
    assert third_person("have") == "has"
    assert third_person("study") == "studies"


def test_article_by_sound_not_spelling():
    assert article("hour") == "an"
    assert article("university") == "a"
    assert article("apple") == "an"
    assert article("model") == "a"


# --- agreement -------------------------------------------------------------------
def test_agreement_follows_the_subject():
    r = Realiser(seed=0)
    # number is a FEATURE, not something inferred from a trailing "s": guessing plurality from
    # spelling gets "series" and "news" wrong and hides real bugs.
    plural_subject = Clause(subject=NP(noun="test", number="pl"), verb="pass",
                            tense="present").realise()
    singular = Clause(subject=NP(noun="test"), verb="pass", tense="present").realise()
    assert plural_subject.lower().startswith("the tests pass"), plural_subject
    assert "passes" in singular, singular


def test_an_existing_determiner_is_not_doubled():
    """'A the day felt' was the first thing this module ever produced."""
    np_ = NP(noun="the day")
    assert not np_.realise().lower().startswith("a the"), np_.realise()


def test_the_pronoun_i_is_capitalised():
    assert NP(noun="i", pronoun="i", proper=True).realise() == "I"


# --- generation ------------------------------------------------------------------
def test_it_writes_sentences_that_are_not_in_the_source():
    """The whole point. An extractive summary scores 0.0 here by construction."""
    out = narrate([Ep("2026-10-29", SOURCE, {"emotion": "grief", "intensity": 0.7})], seed=1)
    assert novelty(out, SOURCE) > 0.4, (novelty(out, SOURCE), out)


def test_an_extractive_summary_scores_zero_novelty():
    """The baseline that proves the metric means something: quoting cannot score."""
    quoted = summarise(SOURCE, 3)
    assert novelty(quoted, SOURCE) == 0.0, quoted


def test_lexicalisation_varies_with_the_seed():
    outs = {Realiser(seed=s).realise_message(Message(subject="you", verb="fix", obj="cache"))
            for s in range(6)}
    assert len(outs) > 1, outs


def test_a_sentence_with_no_subject_verb_is_skipped_not_invented():
    """No message means no sentence. Inventing one would be fabrication dressed as generation."""
    out = narrate([Ep("2026-10-29", "the deploy went out.", {})], seed=1)
    assert "deploy" not in out.lower() or out.strip() == "", out


def test_two_clauses_are_joined_into_one_sentence():
    r = Realiser(seed=1)
    out = r.realise_all([Message(subject="you", verb="fix", obj="cache", weight=0.6),
                         Message(subject="you", verb="build", obj="model", weight=0.9)])
    assert out.count(".") == 1, out
    assert ", and" in out, out


def test_a_feeling_is_said_as_a_clause_not_a_fragment():
    out = narrate([Ep("2026-10-29", SOURCE, {"emotion": "grief", "intensity": 0.8})], seed=1)
    assert "felt like grief" in out.lower(), out


def test_the_output_is_capitalised_and_punctuated():
    out = narrate([Ep("2026-10-29", SOURCE, {"emotion": "grief", "intensity": 0.7})], seed=2)
    body = out.split(":", 1)[-1].strip()
    assert body[:1].isupper(), body
    assert body.rstrip().endswith("."), body
    assert "  " not in out, out


def test_the_whole_pipeline_runs_over_several_days():
    eps = [Ep("2026-10-29", SOURCE, {"emotion": "grief", "intensity": 0.7}),
           Ep("2026-10-30", "we talked about tax and you were relieved.", {"emotion": "joy", "intensity": 0.6})]
    out = narrate(eps, seed=1)
    assert "2026-10-29" in out and "2026-10-30" in out
    assert len(out.splitlines()) == 2


def test_narration_is_deterministic_for_a_seed():
    eps = [Ep("2026-10-29", SOURCE, {"emotion": "grief", "intensity": 0.7})]
    assert narrate(eps, seed=4) == narrate(eps, seed=4)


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
