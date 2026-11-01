"""Continuity: a mood that persists, a world that learns, a voice that does not lie."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.mood import HALF_LIFE_MIN, Mood
from ira_ai.persona import Voice, brief
from ira_ai.world import World

T0 = 1_800_000_000.0


# --- mood ---------------------------------------------------------------------
def test_a_message_moves_her_now():
    m = Mood(updated_at=T0)
    before = m.read(T0)["pleasure"]
    after = m.note("I am so happy today", T0)["pleasure"]
    assert after > before, (before, after)


def test_the_mood_carries_into_the_next_turn():
    """The failure this prevents is emotional amnesia: being told something hard and being
    cheerful two turns later because nothing carried."""
    m = Mood(updated_at=T0)
    m.note("I am devastated and completely stuck", T0)
    later = m.read(T0 + 60)                      # one minute later, next turn
    assert later["pleasure"] < 0.0, later


def test_the_mood_decays_toward_her_baseline():
    m = Mood(updated_at=T0)
    m.note("I am devastated and completely stuck", T0)
    one_min = m.read(T0 + 60)["pleasure"]
    four_hours = m.read(T0 + 4 * 60 * HALF_LIFE_MIN)["pleasure"]
    assert four_hours > one_min, (one_min, four_hours)
    assert abs(four_hours - m.baseline[0]) < 0.1, four_hours


def test_contagion_is_partial_not_total():
    """A friend who becomes exactly as upset as you are is no help to you."""
    m = Mood(updated_at=T0)
    read = m.note("I am devastated and completely stuck", T0)
    assert read["pleasure"] > -1.0 and read["pleasure"] > -0.9


def test_a_neutral_message_does_not_move_her():
    m = Mood(updated_at=T0)
    before = m.read(T0)["pleasure"]
    after = m.note("the build passed", T0)["pleasure"]
    assert abs(after - before) < 1e-6


def test_the_mood_survives_a_restart():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "mood.json")
    m = Mood(updated_at=T0)
    m.note("I am devastated and completely stuck", T0)
    m.save(p)
    back = Mood.load(p)
    assert abs(back.pleasure - m.pleasure) < 1e-9
    assert back.baseline == m.baseline


# --- world --------------------------------------------------------------------
def test_a_fact_stated_twice_gets_more_confident():
    w = World()
    a = w.observe("preference", "he likes tea", now=T0)
    c1 = a.confidence
    w.observe("preference", "he likes tea", now=T0)
    assert w.beliefs["preference"].confidence > c1


def test_a_contradiction_decays_the_old_belief_instead_of_overwriting_it():
    w = World()
    w.observe("preference", "he likes tea", now=T0)
    w.observe("preference", "he likes tea", now=T0)
    b = w.observe("preference", "he hates tea", now=T0)
    assert b.confidence < 0.7
    assert any("conflict" in e for e in b.evidence), b.evidence
    assert "tea" in b.value


def test_enough_contradiction_corrects_the_belief():
    w = World()
    w.observe("preference", "he likes tea", now=T0)
    for _ in range(3):
        w.observe("preference", "he hates tea", now=T0)
    assert w.beliefs["preference"].value == "he hates tea"


def test_an_unconfirmed_belief_is_labelled_as_such():
    w = World()
    w.observe("preference", "he likes tea", now=T0)
    w.observe("preference", "he hates tea", now=T0)
    b = w.beliefs["preference"]
    assert b.provisional is True
    assert "unconfirmed" in w.brief()


def test_explicit_statements_are_remembered():
    w = World()
    w.remember("my name is Aryan and I am building ira-ai-model", now=T0)
    assert any("Aryan" in b.value for b in w.beliefs.values())
    assert any("ira-ai-model" in b.value for b in w.beliefs.values())


def test_recall_surfaces_the_relevant_belief():
    w = World()
    w.observe("project", "ira-ai-model rebuild", now=T0)
    w.observe("preference", "he likes tea", now=T0)
    hits = w.recall("how is the rebuild going")
    assert hits and "ira-ai-model" in hits[0].value


def test_the_world_survives_a_restart():
    d = tempfile.mkdtemp()
    w = World(os.path.join(d, "world.json"))
    w.observe("project", "ira-ai-model", now=T0)
    w.save()
    back = World(os.path.join(d, "world.json")).load()
    assert back.beliefs["project"].value == "ira-ai-model"


# --- voice --------------------------------------------------------------------
def test_a_number_survives_the_voice():
    out = Voice().shape("Tax is ₹97,500 this year.", hour=12)
    assert "₹97,500" in out


def test_she_does_not_add_an_emoji_he_did_not_use():
    out = Voice().shape("The build passed 🙂", hour=12, his_message="the build passed")
    assert "🙂" not in out


def test_late_at_night_she_is_shorter_and_nudges_once():
    long = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five. Sentence six."
    out = Voice().shape(long, hour=1)
    assert "late" in out.lower()
    assert out.count(".") < long.count(".")


def test_a_hard_moment_gets_no_false_cheer():
    out = Voice().shape("Great news! Yay! Your test failed.", hour=14,
                        his_pleasure=-0.6, empathy="compassionate")
    assert "yay" not in out.lower()


def test_corporate_padding_is_removed():
    out = Voice().shape("Certainly! I hope this helps. The answer is 42.", hour=12)
    assert "certainly" not in out.lower() and "hope this helps" not in out.lower()
    assert "42" in out


def test_the_brief_carries_mood_and_world():
    b = brief({"emotion": "sadness", "pleasure": -0.5, "arousal": -0.2, "dominance": -0.3},
              "project: ira-ai-model", hour=14)
    assert "sadness" in b and "ira-ai-model" in b


def test_the_brief_mentions_the_hour_when_it_matters():
    assert "late night" in brief({"emotion": "calm"}, "", hour=2)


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
