"""Growing parameters is a consequence of data, not of ambition."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.growth import (HIGH_RATIO, LOW_RATIO, TOKENS_PER_PARAM, config_for, decide, flops,
                           observe, supported_params, tokens_per_param)


def test_the_rule_is_twenty_tokens_per_parameter():
    assert TOKENS_PER_PARAM == 20.0
    assert supported_params(20_000_000) == 1_000_000


def test_an_oversized_model_is_told_to_shrink():
    """The uncomfortable finding: at today's 1.2M tokens, even the 218K model is 3.6x too big."""
    p = decide(218_240, 1_200_000)
    assert p.action == "SHRINK", p
    assert p.target_params < p.current_params


def test_a_data_rich_model_is_told_to_grow():
    p = decide(218_240, 12_000_000)
    assert p.action == "GROW", p
    assert p.target_params > p.current_params
    assert p.target_params == supported_params(12_000_000)


def test_the_healthy_band_holds():
    p = decide(218_240, 4_400_000)          # ~20 tokens per parameter
    assert p.action == "HOLD", p
    assert LOW_RATIO < p.tokens_per_param < HIGH_RATIO


def test_growth_never_happens_without_data_moving():
    """Wanting a bigger model is not a reason to build one."""
    same = decide(218_240, 4_400_000)
    assert same.action == "HOLD"


def test_every_plan_needs_approval():
    for params, tokens in ((218_240, 1_200_000), (218_240, 12_000_000), (218_240, 4_400_000)):
        assert decide(params, tokens).needs_approval is True


def test_a_growth_plan_carries_a_cost_and_a_bar():
    p = decide(218_240, 12_000_000)
    assert p.flops > 0 and p.est_minutes_cpu > 0
    assert "bigram" in p.acceptance_bar.lower()


def test_the_config_lands_near_the_parameter_budget():
    for target in (60_000, 218_000, 600_000, 2_068_176):
        cfg = config_for(target)
        from ira_ai.model import Config, Model
        n = Model(Config(**cfg)).n_params()
        assert 0.6 * target <= n <= 1.8 * target, (target, n, cfg)


def test_config_is_always_a_valid_model():
    """The real invariants: heads divide d, and the KV heads divide the query heads — otherwise
    grouped-query attention cannot repeat the KV tensor and the model will not build."""
    from ira_ai.model import Config, Model
    for target in (60_000, 300_000, 2_000_000):
        cfg = config_for(target)
        assert cfg["d"] % cfg["heads"] == 0, cfg
        assert cfg["heads"] % cfg["kv_heads"] == 0, cfg
        assert cfg["layers"] <= 8, cfg
        assert Model(Config(**cfg)).n_params() > 0


def test_flops_follows_the_six_nd_rule():
    assert flops(1000, 20_000) == 6 * 1000 * 20_000


def test_observe_counts_the_tokens_it_can_see():
    p = observe("x" * 4_000_000, 218_240)
    assert p.tokens == 4_000_000
    assert p.action == "HOLD"


def test_tokens_per_param_is_reported_honestly():
    assert tokens_per_param(218_240, 1_200_000) == round(1_200_000 / 218_240, 2)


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
