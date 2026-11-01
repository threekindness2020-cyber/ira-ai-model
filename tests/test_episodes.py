"""Summarisation and the storyline: measured against a bar, and remembered across sessions."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.agent import Agent
from ira_ai.episodes import PROMOTE_IMPORTANCE, Episode, Episodes
from ira_ai.summarize import (evaluate, first_n_baseline, random_baseline, score_sentences,
                              sentences, summarise, term_recall)

T0 = 1_800_000_000.0
LONG = (
    "Good morning. I fixed the packing cache and the resume warmup today. The cache was rebuilt on "
    "every resume, which cost ninety seconds per run and pushed two runs past the sandbox cap. After "
    "that I retrained the two million parameter model, but it only reached six hundred steps, so the "
    "held-out loss was worse than the smaller model. Then we talked about your tax for the year and "
    "you were relieved. Anyway, dinner was late."
)


# --- the summariser, against a bar ---------------------------------------------
def test_the_summary_beats_first_n_and_random():
    """A summariser that cannot beat 'take the first few lines' is not a summariser."""
    r = evaluate(LONG, 3)
    assert r["beats_baselines"], r
    assert r["ours"] > r["first_n"] and r["ours"] > r["random"], r


def test_it_drops_the_greeting_and_the_small_talk():
    s = summarise(LONG, 3).lower()
    assert "good morning" not in s
    assert "dinner" not in s


def test_the_summary_keeps_the_substance():
    s = summarise(LONG, 3).lower()
    assert "cache" in s or "resume" in s
    assert "model" in s or "steps" in s


def test_the_summary_reads_in_the_original_order():
    s = summarise(LONG, 3)
    assert s.index("cache") < s.index("model"), s


def test_a_long_sentence_has_to_earn_its_place():
    """A rambling sentence is penalised so it cannot win on word count alone.

    Asserted on the penalty itself rather than on a contrived ranking: with only two sentences the
    centroid IS the long one, so it can win on centrality legitimately. What must be true is that its
    score is discounted below what its raw components would give.
    """
    text = "Short line about the cache. " + ("filler " * 60) + "end of the filler sentence."
    filler = [s for s in score_sentences(text) if "filler" in s.text][0]
    raw = 0.62 * filler.centrality + 0.18 * filler.position + 0.20 * filler.salience
    assert filler.score < raw, (filler.score, raw)


def test_salience_can_lift_a_sentence():
    text = "The launch failed badly. The build passed. Nothing else happened."
    plain = [s.text for s in score_sentences(text)]
    lifted = summarise(text, 1, salience={0: 1.0})
    assert lifted.startswith("The launch"), (plain, lifted)


def test_compression_actually_compresses():
    r = evaluate(LONG, 2)
    assert r["compression"] < 0.8, r


# --- episodes ------------------------------------------------------------------
def _ep(path=""):
    return Episodes(path)


def test_a_quiet_session_is_not_promoted():
    ep = _ep()
    e = ep.record(["hello", "hi"], day="2026-10-30", now=T0)
    assert e.promoted is False, e


def test_an_emotional_peak_promotes_a_session_however_short():
    """A quiet Tuesday is forgettable; a quiet Tuesday that broke him is not."""
    ep = _ep()
    e = ep.record(["I am devastated"], peak={"emotion": "grief", "intensity": 0.9},
                  day="2026-10-30", now=T0)
    assert e.promoted is True


def test_importance_rises_with_substance_and_facts():
    ep = _ep()
    small = ep.record(["ok"], day="2026-10-28", now=T0)
    big = ep.record([LONG, LONG, LONG], facts=["person:name", "project", "preference"],
                    day="2026-10-29", now=T0 + 100)
    assert big.importance > small.importance
    assert big.importance >= PROMOTE_IMPORTANCE


def test_the_storyline_is_ordered_and_bounded():
    ep = _ep()
    for i, d in enumerate(["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04"]):
        ep.record([LONG], day=d, now=T0 + i)
    s = ep.storyline(days=2)
    assert "2026-10-03" in s and "2026-10-04" in s
    assert "2026-10-01" not in s
    assert s.index("2026-10-03") < s.index("2026-10-04")


def test_the_storyline_carries_the_emotional_tag_only_when_it_mattered():
    ep = _ep()
    ep.record([LONG], peak={"emotion": "grief", "intensity": 0.8}, day="2026-10-05", now=T0)
    ep.record([LONG], day="2026-10-06", now=T0 + 100)
    s = ep.storyline()
    assert "[grief]" in s
    assert s.count("[") == 1, s


def test_a_callback_finds_the_right_day_by_topic():
    ep = _ep()
    ep.record(["we fixed the packing cache"], day="2026-10-29", now=T0)
    ep.record(["the tax filing went through"], day="2026-10-30", now=T0 + 100)
    hits = ep.callback("what happened with the cache?")
    assert hits and hits[0].day == "2026-10-29", [h.day for h in hits]


def test_two_sessions_on_one_day_extend_rather_than_replace():
    ep = _ep()
    ep.record(["we fixed the cache"], day="2026-10-31", now=T0)
    e = ep.record(["then the tax refund came"], day="2026-10-31", now=T0 + 60)
    assert "cache" in e.summary and "tax" in e.summary
    assert len(ep.by_day) == 1


def test_episodes_survive_a_restart():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "ep.json")
    ep = Episodes(p)
    ep.record([LONG], peak={"emotion": "joy", "intensity": 0.7}, day="2026-10-31", now=T0)
    ep.save()
    back = Episodes(p).load()
    assert back.by_day["2026-10-31"].summary
    assert back.by_day["2026-10-31"].promoted is True


# --- the agent actually uses it --------------------------------------------------
def test_a_session_becomes_an_episode_and_a_callback():
    d = tempfile.mkdtemp()
    ep = Episodes(os.path.join(d, "ep.json"))
    a = Agent(episodes=ep, clock=lambda: T0)
    a.answer("we fixed the packing cache today")
    a.answer("the resume warmup was wrong too")
    e = a.end_session(day="2026-10-29")
    assert e.summary and e.turns == 2

    b = Agent(episodes=ep, clock=lambda: T0 + 86400)
    run = b.answer("what happened with the cache?")
    assert "last time we talked about this" in run.callback, run.callback


def test_the_session_buffer_clears_after_closing():
    a = Agent(clock=lambda: T0)
    a.answer("one")
    a.answer("two")
    a.end_session(day="2026-10-29")
    assert a.session == []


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
