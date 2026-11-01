"""Experiments: the protocol is written before the result is seen, and noise is reported."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.experiment import (Protocol, evaluate, gridworld_compare, mcse_rate, reps_for, report,
                               run)
from ira_ai.skills.simlab import Grid

MAP = ["S....", ".##..", "..#..", "..##.", "....G"]


def _proto(**kw):
    base = dict(aims="a", dgm="b", estimand="c", methods=["good", "bad"], n_reps=20, seed=1,
                threshold=0.2, expected_if_true="good wins", falsifier="good is within noise")
    base.update(kw)
    return Protocol(**base)


def test_a_protocol_without_a_falsifier_is_not_a_protocol():
    try:
        Protocol(aims="a", dgm="b", estimand="c", expected_if_true="it works").freeze()
    except ValueError:
        return
    raise AssertionError("a protocol with no falsifier was accepted")


def test_an_unfrozen_protocol_cannot_be_run():
    """Sealing is the point: an unfrozen protocol can be edited after the numbers appear."""
    try:
        run(_proto(), {"good": lambda seed: 1.0, "bad": lambda seed: 0.0})
    except RuntimeError:
        return
    raise AssertionError("an unfrozen protocol was run")


def test_mcse_stays_non_zero_at_the_boundaries():
    """sqrt(p(1-p)/n) reports perfect certainty from 20/20, which is a lie. Wilson does not."""
    assert mcse_rate([1.0] * 20) > 0
    assert mcse_rate([0.0] * 20) > 0
    assert mcse_rate([1.0, 0.0] * 10) > mcse_rate([1.0] * 20)


def test_reps_are_chosen_for_a_target_error():
    assert reps_for(0.05) == 100
    assert reps_for(0.1) == 25


def test_a_clear_difference_is_confirmed():
    p = _proto().freeze()
    r = run(p, {"good": lambda seed: 1.0, "bad": lambda seed: 0.0})
    evaluate(r)
    assert r.verdict.startswith("confirmed"), r.verdict


def test_a_difference_inside_the_noise_is_inconclusive():
    import random
    rng = random.Random(0)
    p = _proto(n_reps=10).freeze()
    r = run(p, {"good": lambda seed: float(rng.random() < 0.5),
                "bad": lambda seed: float(rng.random() < 0.5)})
    evaluate(r)
    assert "inconclusive" in r.verdict, r.verdict


def test_a_reversed_result_is_falsified_not_reinterpreted():
    p = _proto().freeze()
    r = run(p, {"good": lambda seed: 0.0, "bad": lambda seed: 1.0})
    evaluate(r)
    assert r.verdict.startswith("falsified"), r.verdict


def test_the_report_prints_the_protocol_before_the_numbers():
    p = _proto().freeze()
    r = run(p, {"good": lambda seed: 1.0, "bad": lambda seed: 0.0})
    evaluate(r)
    text = report(r)
    assert text.index("Falsifier") < text.index("1.0000")
    assert "MCSE" in text


def test_the_same_seed_gives_the_same_answer():
    p = _proto().freeze()
    a = run(p, {"good": lambda seed: 1.0, "bad": lambda seed: 0.0})
    b = run(p, {"good": lambda seed: 1.0, "bad": lambda seed: 0.0})
    assert a.means == b.means


def test_the_gridworld_experiment_runs_end_to_end():
    p = _proto(methods=["greedy_q", "random"], n_reps=6).freeze()
    r = run(p, gridworld_compare(lambda seed: Grid(MAP)))
    evaluate(r)
    assert r.means["greedy_q"] >= r.means["random"], r.means
    assert r.verdict


def test_a_missing_simulator_is_noted_not_crashed():
    p = _proto(methods=["good", "absent"]).freeze()
    r = run(p, {"good": lambda seed: 1.0})
    assert "no simulator for absent" in r.notes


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
