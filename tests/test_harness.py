"""The turn loop: deterministic routing first, honest fallback, redacted trace."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.context import build
from ira_ai.harness import Harness, Skill, not_wired
from ira_ai.memory import DAY, Memory

NOW = 1_800_000_000.0


def test_context_respects_the_budget():
    m = Memory()
    for i in range(12):
        m.add(f"note number {i} about the checkpoint and the loader " + "x" * 200,
              source=f"s{i}", now=NOW)
    r = m.retrieve("checkpoint loader", k=12, now=NOW)
    ctx = build(r, budget_tokens=120)
    assert ctx.used_tokens <= 120, ctx.used_tokens
    assert ctx.dropped > 0, "a budget that drops nothing is not a budget"


def test_context_carries_provenance_and_marks_stale_items():
    m = Memory(stale_after_days=30)
    m.add("the loader is in utils/loader.py", source="old note",
          verified_at=NOW - 100 * DAY, now=NOW)
    ctx = build(m.retrieve("loader", now=NOW), budget_tokens=600)
    assert ctx.items and ctx.items[0].source == "old note"
    assert ctx.items[0].stale is True
    assert "unverified" in ctx.as_text()
    assert any("hypothesis" in n for n in ctx.notes)


def test_a_skill_fires_before_any_model_judgement():
    """The skill is a plain predicate and runs first; a language model, if one is wired, is not
    consulted at all on a turn a skill can answer."""
    called = {"generate": 0}
    def generate(payload):
        called["generate"] += 1
        return "model answer"
    h = Harness(clock=lambda: NOW, generate=generate)
    h.add_skill(Skill("echo", lambda msg: msg.startswith("ping"), lambda p: "pong"))
    t = h.turn("ping please")
    assert t.skill == "echo"
    assert "pong" in t.answer, t.answer          # composed from the skill, not from a model
    assert called["generate"] == 0, "the model was consulted even though a skill matched"
    assert t.trace["composed_by"] == "skill"


def test_no_skill_match_falls_back_honestly():
    h = Harness(clock=lambda: NOW)
    t = h.turn("something nobody wrote a skill for")
    assert t.skill is None
    assert t.answer == not_wired({})
    assert "won't invent an answer" in t.answer
    assert t.trace["composed_by"] == "fallback"


def test_a_failing_postcondition_marks_the_output_a_proposal():
    h = Harness(clock=lambda: NOW)
    h.add_skill(Skill("bad", lambda m: True, lambda p: "garbage",
                      postcondition=lambda out: out.startswith("{")))
    t = h.turn("anything")
    assert "FAILED" in t.trace.get("postcondition", ""), t.trace


def test_a_broken_matcher_does_not_kill_the_turn():
    def boom(msg):
        raise RuntimeError("nope")
    h = Harness(clock=lambda: NOW)
    h.add_skill(Skill("boom", boom, lambda p: "x"))
    t = h.turn("hello")
    assert t.skill is None and "raised" in t.trace["route"]


def test_the_trace_is_redacted_at_write_time():
    h = Harness(clock=lambda: NOW)
    h.turn("mail me at aryan@example.com and use token ghp_abcdefghijklmnopqrstuvwxyz123456")
    tr = h.trace()[0]
    blob = str(tr)
    assert "aryan@example.com" not in blob and "ghp_" not in blob, blob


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
