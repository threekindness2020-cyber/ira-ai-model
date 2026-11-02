"""The agent loop: routing, tool discipline, grounding, and the abstention path."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.agent import Agent, grounded_sentences, looks_like_a_question
from ira_ai.skills import default_registry
from ira_ai.tools import Tool, ToolRegistry, ToolResult

EVIDENCE = ("The Ebbinghaus forgetting curve measures the decline of memory retention over time. "
            "It shows how information is lost when there is no attempt to retain it. "
            "The curve was described by Hermann Ebbinghaus in 1885 in his book on memory. "
            "Unrelated sentence about weather patterns in the southern hemisphere.")


def _stub(text=EVIDENCE, url="https://example.org/x"):
    reg = ToolRegistry()
    reg.add(Tool("web_search", "stub search",
                 lambda query, chars=900: ToolResult(
                     True, data={"title": "stub", "extract": text, "url": url}),
                 requires=("query",)))
    return reg


def test_a_skill_answers_without_touching_a_tool():
    reg = _stub()
    a = Agent(tools=reg, skills=list(default_registry().skills.values()))
    run = a.answer("what is my tax on 15 lakh")
    assert run.mode == "skill" and "₹97,500" in run.answer
    assert reg.calls == [], "a tool was called for a question a skill could answer"


def test_a_question_routes_to_research_and_cites_its_source():
    a = Agent(tools=_stub(), skills=list(default_registry().skills.values()))
    run = a.answer("who described the forgetting curve in 1885?")
    assert run.mode == "research", run.mode
    assert run.grounded is True
    assert "memory retention" in run.answer
    assert "https://example.org/x" in run.answer


def test_personal_questions_stay_local_and_never_reach_the_search_tool():
    reg = _stub()
    a = Agent(tools=reg)
    run = a.answer("what is my home address?")
    assert run.mode == "abstain"
    assert run.stopped_by == "privacy boundary"
    assert "kept this question local" in run.answer
    assert reg.calls == [], reg.calls
    result = a.research("what is my home address?")
    assert result["coverage"] == 0.0
    assert reg.calls == [], reg.calls


def test_general_tell_me_questions_are_still_searchable():
    reg = _stub()
    a = Agent(tools=reg)
    run = a.answer("tell me about the Ebbinghaus forgetting curve")
    assert run.mode == "research", run.mode
    assert reg.calls, "public reference question was incorrectly blocked"


def test_grounding_picks_the_sentences_that_answer_the_question():
    cites = grounded_sentences(EVIDENCE, "what does the forgetting curve show about memory retention")
    assert cites, "nothing grounded"
    assert "retention" in cites[0].lower()
    assert not any("weather" in c.lower() for c in cites), "an irrelevant sentence was cited"


def test_no_grounding_means_abstention_not_invention():
    """The most important test in this file: when the evidence does not cover the question, the
    agent must say so rather than assemble something that sounds like an answer."""
    a = Agent(tools=_stub(text="Unrelated sentence about weather patterns in the southern hemisphere."))
    run = a.answer("what is the boiling point of mercury?")
    assert run.mode == "abstain", run.mode
    assert "did not contain an answer" in run.answer
    assert run.grounded is False


def test_an_unknown_tool_is_refused_before_it_runs():
    reg = ToolRegistry()
    res = reg.call("rm_rf", path="/")
    assert res.ok is False and "unknown tool" in res.error
    assert reg.calls[-1]["ok"] is False


def test_duplicate_tools_cannot_silently_replace_the_registered_implementation():
    reg = ToolRegistry()
    original = Tool("lookup", "the original", lambda: ToolResult(True, data="original"))
    reg.add(original)
    try:
        reg.add(Tool("lookup", "replacement", lambda: ToolResult(True, data="replacement")))
    except ValueError as exc:
        assert "already registered" in str(exc)
    else:
        raise AssertionError("a duplicate tool silently replaced the original implementation")
    assert reg.call("lookup").data == "original"


def test_a_missing_argument_is_refused_by_the_harness():
    reg = _stub()
    res = reg.call("web_search")
    assert res.ok is False and "missing argument" in res.error


def test_a_raising_tool_does_not_crash_the_loop():
    reg = ToolRegistry()
    def boom(query, chars=900):
        raise RuntimeError("upstream died")
    reg.add(Tool("web_search", "raises", boom))
    res = reg.call("web_search", query="x")
    assert res.ok is False and res.retryable is True
    a = Agent(tools=reg)
    run = a.answer("what is the capital of peru?")
    assert run.mode == "abstain", run.mode


def test_a_tool_that_returns_prose_instead_of_an_envelope_is_rejected():
    reg = ToolRegistry()
    reg.add(Tool("web_search", "returns a string", lambda query, chars=900: "just text"))
    res = reg.call("web_search", query="x")
    assert res.ok is False and "envelope" in res.error


def test_the_loop_stops_on_a_repeated_query():
    a = Agent(tools=_stub(text="nothing relevant here at all, weather only."), max_queries=3)
    run = a.answer("what is the boiling point of mercury?")
    tools = [s for s in run.steps if s.action == "tool"]
    assert len(tools) <= 4, tools


def test_short_greetings_do_not_trigger_a_search():
    a = Agent(tools=_stub())
    run = a.answer("hello")
    assert run.mode == "conversation"
    assert not any(s.action == "tool" for s in run.steps)


def test_the_trace_records_every_transition():
    a = Agent(tools=_stub(), skills=list(default_registry().skills.values()))
    run = a.answer("who described the forgetting curve in 1885?")
    actions = [s["action"] for s in run.trace()]
    # a "skill" step may appear first: `affect` matches every message and logs its attempt before
    # failing its postcondition, which is the router working as designed.
    assert "plan" in actions and "tool" in actions and "verify" in actions, actions
    assert actions[-1] in ("compose", "stop"), actions


def test_looks_like_a_question():
    assert looks_like_a_question("what is the capital of peru?")
    assert looks_like_a_question("explain how a transformer works")
    assert not looks_like_a_question("hello")
    assert not looks_like_a_question("I am tired")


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
