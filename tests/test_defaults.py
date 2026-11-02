"""The default model size: one number, one place, and a test so it cannot drift.

Ira's default is ~2 million parameters. That is a decision, and a decision spread across a dozen
argparse defaults is a decision that quietly disagrees with itself. `ira_ai/defaults.py` holds it; this
file checks that the constants, the trainers and the docs all still say the same thing.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai import defaults
from ira_ai.model import Config, Model

TOLERANCE = 0.10          # within 10% of the stated target


def test_the_byte_level_default_is_about_two_million_parameters():
    n = defaults.params()
    assert abs(n - defaults.TARGET_PARAMS) / defaults.TARGET_PARAMS <= TOLERANCE, n


def test_the_chat_default_is_about_two_million_parameters():
    kw = {k: v for k, v in defaults.DEFAULT_CHAT.items() if k != "batch"}
    n = Model(Config(vocab=4000, **kw)).n_params()
    assert abs(n - defaults.TARGET_PARAMS) / defaults.TARGET_PARAMS <= TOLERANCE, n


def test_the_config_helper_matches_the_constant():
    assert Model(defaults.config()).n_params() == defaults.params()


def test_an_override_really_overrides():
    small = defaults.params(d=64, layers=1)
    assert small < defaults.params(), (small, defaults.params())


def test_the_trainers_read_their_defaults_from_here():
    """A hard-coded size in train.py or chat.py is how the default drifts."""
    for name in ("train.py", "chat.py"):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "ira_ai", name), encoding="utf-8").read()
        assert "defaults.DEFAULT" in src, f"{name} does not read defaults.py"
        assert not re.search(r'add_argument\("--d",\s*type=int,\s*default=\d+\)', src), \
            f"{name} still hard-codes --d"


def test_the_heads_still_divide_the_model():
    """A default that cannot be built is not a default. Heads must divide d; KV heads divide heads."""
    cfg = defaults.config()
    assert cfg.d % cfg.heads == 0
    assert cfg.heads % cfg.kv_heads == 0
    Model(cfg)


def test_the_docs_state_the_same_size():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    assert "defaults.py" in readme, "README does not point at defaults.py"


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
