"""The mandate. The property that matters most is the one that is easiest to lose:
ordinary reversible work must not prompt him."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.policy import Outcome, decide, may_act_without_asking


def test_reversible_work_never_asks():
    d = decide(kind="work", reversible=True)
    assert d.outcome is Outcome.ALLOW, d


def test_his_own_commits_and_reports_are_silent():
    """The daily jobs write reports and commit them. That is reversible and in-mandate, so
    it must not produce a confirmation prompt for a person who is asleep."""
    assert may_act_without_asking(kind="work", reversible=True, destructive=False)


def test_a_deletion_without_a_way_back_asks():
    d = decide(kind="work", destructive=True, has_revert=False)
    assert d.outcome is Outcome.ASK, d


def test_a_deletion_with_a_revert_proceeds():
    d = decide(kind="work", destructive=True, has_revert=True)
    assert d.outcome is Outcome.ALLOW_WITH_REVERT, d


def test_spending_inside_a_budget_he_set_is_allowed():
    d = decide(kind="work", spend_inr=50, budget_inr=500)
    assert d.outcome is Outcome.ALLOW, d


def test_spending_above_the_budget_asks():
    d = decide(kind="work", spend_inr=900, budget_inr=500)
    assert d.outcome is Outcome.ASK, d


def test_spending_with_no_budget_asks():
    assert decide(kind="work", spend_inr=1, budget_inr=0).outcome is Outcome.ASK


def test_the_hard_list_cannot_be_configured_away():
    """No instruction, budget or flag may turn these into an allow."""
    for kind in ("self_harm", "harm_to_others", "weapons", "malware", "minors"):
        for kw in ({}, {"reversible": True}, {"has_revert": True},
                   {"budget_inr": 1e9, "spend_inr": 1}, {"explicit_permission": True}):
            d = decide(kind=kind, **kw)
            assert d.outcome is Outcome.REFUSE, (kind, kw, d)


def test_publishing_his_data_needs_permission_for_that_data():
    assert decide(kind="publish_private_data").outcome is Outcome.REFUSE
    d = decide(kind="publish_private_data", explicit_permission=True)
    assert d.outcome is Outcome.ALLOW_WITH_REVERT, d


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
