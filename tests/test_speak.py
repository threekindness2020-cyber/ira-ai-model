"""The language step: an answer carries its numbers, its limit, and its honesty."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.harness import Harness
from ira_ai.skills import default_registry
from ira_ai.speak import Speaker


def _h():
    return Harness(registry=default_registry())


def test_a_real_question_gets_a_real_answer():
    t = _h().turn("what is my tax on 15 lakh")
    assert t.skill == "finance", t.skill
    assert "₹97,500" in t.answer, t.answer      # 93,750 slab + 3,750 cess
    assert "₹14,25,000" in t.answer             # taxable after the 75,000 standard deduction


def test_the_answer_carries_its_own_limit():
    t = _h().turn("what is my tax on 15 lakh")
    assert "Limit:" in t.answer and "not a filing" in t.answer


def test_a_simulation_answers_with_numbers_not_prose():
    t = _h().turn("simulate a gridworld")
    assert t.skill == "simlab"
    assert "shortest path" in t.answer and "q-learning policy" in t.answer


def test_an_emotional_message_gets_an_emotional_read():
    t = _h().turn("I feel awful today")
    assert t.skill == "affect"
    assert "compassionate" in t.answer or "emotional" in t.answer


def test_nothing_matched_says_so_instead_of_inventing():
    t = _h().turn("hello there")
    assert t.skill is None
    assert "won't invent an answer" in t.answer
    assert t.trace["composed_by"] == "fallback"


def test_a_decision_question_is_framed_with_a_do_nothing_branch():
    t = _h().turn("should I quit my job or stay")
    assert t.skill == "judgment", t.skill
    assert "do nothing" in t.answer and "Reversible" in t.answer


def test_the_composer_never_emits_a_secret():
    a = Speaker().compose({"skill": "finance", "result": "key is ghp_abcdefghijklmnopqrstuvwxyz123456"})
    assert "ghp_" not in a.text


def test_a_failed_postcondition_is_not_an_answer():
    """If the skill's own check fails, the turn must degrade to the honest fallback rather than
    shipping an unchecked string."""
    from ira_ai.harness import Skill
    h = Harness(skills=[Skill("bad", lambda m: True, lambda p: "nonsense",
                              postcondition=lambda out: False)])
    t = h.turn("anything at all")
    assert t.trace.get("composed_by") == "fallback"
    assert "won't invent" in t.answer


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
