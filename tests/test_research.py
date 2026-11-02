"""Research: decomposition, coverage, gaps, and citations that can only come from a tool."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.research import (Evidence, ResearchState, SubQuestion, decompose, find_contradictions,
                             gather, investigate, synthesize)
from ira_ai.tools import Tool, ToolRegistry, ToolResult
from ira_ai.tools_web import duckduckgo, wikipedia

DOC = ("The forgetting curve measures the decline of memory retention over time. "
       "It shows how information is lost when there is no attempt to retain it.")


def _tools(text=DOC, url="https://example.org/a"):
    reg = ToolRegistry()
    reg.add(Tool("web_search", "stub",
                 lambda query, chars=900: ToolResult(True, data={"title": "t", "extract": text,
                                                                 "url": url}),
                 requires=("query",)))
    return reg


def test_a_question_is_split_into_independent_parts():
    subs = decompose("what is the forgetting curve and how does spaced repetition use it?")
    assert len(subs) >= 2
    assert all(s.text for s in subs)
    assert any("spaced repetition" in s.text for s in subs)


def test_a_comparison_gets_an_extra_aspect():
    subs = decompose("compare sqlite and postgres")
    assert any("differ" in s.text for s in subs), [s.text for s in subs]


def test_coverage_is_computable_not_felt():
    st = ResearchState(question="q", subquestions=[SubQuestion("a"), SubQuestion("b")])
    st.subquestions[0].evidence.append(Evidence("claim", "https://x"))
    assert st.coverage() == 0.5
    assert [s.text for s in st.gaps()] == ["b"]


def test_evidence_only_ever_comes_from_a_tool_result():
    st = ResearchState(question="what is the forgetting curve", subquestions=decompose(
        "what is the forgetting curve"))
    st = gather(st, _tools())
    for sq in st.subquestions:
        for e in sq.evidence:
            assert e.source == "https://example.org/a", e.source


def test_a_failed_subquestion_is_reported_not_hidden():
    st = ResearchState(question="q", subquestions=[SubQuestion("what is the boiling point of mercury")])
    st = gather(st, _tools(text="unrelated text about weather in the southern hemisphere."))
    ans, cites = synthesize(st)
    assert "nothing I could reach covered this" in ans, ans
    assert cites == []


def test_synthesis_can_only_cite_sources_in_the_store():
    st = ResearchState(question="what is the forgetting curve",
                       subquestions=decompose("what is the forgetting curve"))
    st = gather(st, _tools())
    ans, cites = synthesize(st)
    allowed = set(st.citations())
    assert cites and all(c in allowed for c in cites)


def test_a_contradiction_is_recorded_and_not_averaged():
    st = ResearchState(question="q", subquestions=[SubQuestion("how many people")])
    st.subquestions[0].evidence = [Evidence("the figure is 41 million people", "https://a"),
                                   Evidence("the figure is 27 million people", "https://b")]
    found = find_contradictions(st)
    assert found and found[0]["values"] == ["27", "41"], found
    st.contradictions = found           # gather() sets this; here the evidence was set by hand
    ans, _ = synthesize(st)
    assert "not averaged" in ans


def test_the_budget_is_a_limit_not_a_target():
    st = ResearchState(question="q", subquestions=[SubQuestion("a"), SubQuestion("b"),
                                                   SubQuestion("c")], budget=1)
    st = gather(st, _tools())
    assert st.queries_run == 1


def test_a_second_round_asks_the_gap_differently():
    """Repeating the same query against the same source is not a second attempt."""
    class Dead:
        calls = []

        def call(self, name, **kw):
            self.calls.append(kw.get("query"))
            return ToolResult(True, data={"extract": "nothing relevant here", "url": ""})
    d = Dead()
    st = investigate("what is quantum tunnelling", d, budget=6, rounds=2)
    assert st, "investigate returned nothing"
    assert len(set(d.calls)) > 1, d.calls


def test_the_trace_records_every_query():
    st = ResearchState(question="q", subquestions=[SubQuestion("what is the forgetting curve")])
    st = gather(st, _tools())
    assert st.trace and st.trace[0]["query"]


def test_research_refuses_to_send_personal_queries_to_external_tools():
    reg = _tools()
    st = ResearchState(question="what is my home address?",
                       subquestions=[SubQuestion("what is my home address?")])
    st = gather(st, reg)
    assert reg.calls == [], reg.calls
    assert st.trace[0]["error"] == "blocked by privacy policy"


def test_web_tool_functions_enforce_privacy_even_when_called_directly():
    for tool in (wikipedia, duckduckgo):
        result = tool("what is my home address?")
        assert not result.ok
        assert result.meta.get("rejected_by") == "privacy"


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
