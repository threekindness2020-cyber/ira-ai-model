"""The registry gate, and each skill's own proof."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.skills import Registry, SkillError, SkillSpec, default_registry
from ira_ai.skills import affect, executive, finance, judgment, memory_skills, reasoning, simlab, work


def test_every_registered_skill_passes_its_own_selftest():
    rep = default_registry().report()
    # Count the modules, do not hard-code a number: adding a skill should not break a test that is
    # about the GATE, not about how many skills exist.
    from ira_ai.skills import ORDER
    assert rep["skills"] == len(ORDER), rep
    assert rep["failures"] == [], rep["failures"]
    assert rep["checks"] >= 120, rep["checks"]


def test_a_skill_without_a_postcondition_is_refused():
    """An unchecked skill is the confident-but-unchecked failure: plausible output that no
    downstream layer validates. The registry will not hold one."""
    bad = SkillSpec("bad", "0", "no check", lambda m: True, lambda p: "x", None,
                    lambda: [("nothing", True)])
    try:
        Registry().register(bad)
    except SkillError as e:
        assert "postcondition" in str(e)
        return
    raise AssertionError("a skill with no postcondition was registered")


def test_a_skill_whose_selftest_fails_is_refused():
    bad = SkillSpec("liar", "0", "claims to work", lambda m: True, lambda p: "x",
                    lambda o: True, lambda: [("this is false", False)])
    reg = Registry()
    try:
        reg.register(bad)
    except SkillError as e:
        assert "selftest" in str(e)
        assert "liar" not in reg.skills
        return
    raise AssertionError("a skill that fails its own test was registered")


def test_a_crashing_selftest_counts_as_failing():
    def boom():
        raise RuntimeError("nope")
    bad = SkillSpec("boom", "0", "crashes", lambda m: True, lambda p: "x", lambda o: True, boom)
    p, f, fails = bad.prove()
    assert f == 1 and "RuntimeError" in fails[0]


def test_routing_picks_the_specific_skill_first():
    reg = default_registry()
    assert reg.route("what is my tax on 15 lakh").name == "finance"
    assert reg.route("simulate a gridworld please").name == "simlab"
    assert reg.route("review my code for secrets").name == "work"
    assert reg.route("what is the probability I am wrong").name == "reasoning"
    assert reg.route("should I take the offer or wait").name == "judgment"
    # affect matches everything, so it must only win when nothing else does
    assert reg.route("I feel awful today").name == "affect"


def test_each_skill_answers_and_passes_its_postcondition():
    reg = default_registry()
    cases = [
        ("finance", {"op": "tax", "gross": 1_500_000}),
        ("simlab", {}),
        ("affect", {"message": "I am so happy"}),
        ("executive", {"op": "rif"}),
        ("memory_skills", {"op": "review", "grade": 3, "elapsed": 10.0}),
        ("reasoning", {"op": "bayes", "prior": 0.01}),
        ("judgment", {"op": "trust", "ok": True}),
        ("work", {"op": "profile", "values": [1, 2, 3]}),
    ]
    for name, payload in cases:
        spec = reg.skills[name]
        out = spec.handler(payload)
        assert spec.postcondition(out), (name, out)


def test_finance_is_monotonic_and_hits_the_budget_headline():
    seq = [finance.income_tax_new_regime(x)["total_tax"] for x in range(0, 3_000_001, 50_000)]
    assert all(b >= a for a, b in zip(seq, seq[1:])), "more income produced less tax"
    assert finance.income_tax_new_regime(1_275_000, salaried=True)["total_tax"] == 0


def test_affect_handles_negation_in_both_word_orders():
    assert affect.analyze("not happy")["pleasure"] < 0
    assert affect.analyze("khush nahi hoon")["pleasure"] < 0


def test_simlab_solvers_agree_on_the_same_grid():
    g = simlab.Grid(simlab.MAP)
    d = simlab.bfs(g)
    V, pol = simlab.value_iteration(g)
    assert simlab.roll(g, pol) == d, "value iteration and BFS disagree about the shortest path"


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
