"""The four modules nothing tested: textutil, train, ablate, tools_web.

Found by `tools/deep_check.py`, which maps every module against the tests that import it. These are
the plumbing modules — the ones that get edited in a hurry because nothing appears to depend on them,
which is exactly why they are the ones that break quietly.

`tools_web` is exercised WITHOUT the network: the tool objects are built and their failure paths are
checked. A test that hits the internet is a test that fails in a lift.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai import textutil, tools_web
from ira_ai.ablate import evaluate as ablate_evaluate
from ira_ai.model import Config, Model
from ira_ai.train import as_tensor, evaluate, get_batch

try:
    import torch
except ImportError:                       # torch is required, but say so rather than crashing obscurely
    raise SystemExit("torch is required: pip install --index-url https://download.pytorch.org/whl/cpu torch")


# --- textutil -------------------------------------------------------------------
def test_terms_are_lowercase_content_words():
    t = textutil.terms("The Cache was rebuilt ON every resume")
    assert "cache" in t and "the" not in t, t


def test_terms_of_nothing_is_empty_not_an_error():
    assert textutil.terms("") == set()
    assert textutil.terms(None) == set()


def test_grounded_sentences_only_return_what_the_evidence_supports():
    evidence = ("The packing cache was rebuilt on every resume. Dinner was late. "
                "The cache cost ninety seconds per run.")
    got = textutil.grounded_sentences(evidence, "why is the packing cache slow", limit=2)
    assert got, "nothing grounded was returned"
    assert all(isinstance(s, str) and s for s in got)
    assert len(got) <= 2


def test_grounded_sentences_respect_the_character_budget():
    evidence = " ".join(f"Sentence number {i} about the cache." for i in range(40))
    got = textutil.grounded_sentences(evidence, "cache", limit=20, max_chars=120)
    assert sum(len(s) for s in got) <= 120 * 2, sum(len(s) for s in got)


def test_grounded_sentences_with_no_evidence_says_nothing():
    assert textutil.grounded_sentences("", "cache") == []


# --- train ----------------------------------------------------------------------
def _ids(n=400):
    torch.manual_seed(0)
    return torch.randint(0, 64, (n,))


def test_as_tensor_makes_a_long_tensor():
    t = as_tensor([1, 2, 3])
    assert t.dtype == torch.long and tuple(t.shape) == (3,)


def test_get_batch_returns_the_shapes_it_promised():
    x, y = get_batch(_ids(), ctx=8, batch=4, device="cpu")
    assert tuple(x.shape) == (4, 8) and tuple(y.shape) == (4, 8)
    # y is x shifted by one — if it is not, the model learns to copy instead of predict
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_get_batch_refuses_a_corpus_shorter_than_the_context():
    try:
        get_batch(_ids(4), ctx=32, batch=2, device="cpu")
    except Exception as e:
        assert str(e), "raised without a message"
        return
    raise AssertionError("a corpus shorter than ctx produced a batch")


def test_evaluate_returns_a_finite_loss():
    torch.manual_seed(0)
    m = Model(Config(vocab=64, d=32, layers=1, heads=4, kv_heads=2, ctx=8))
    loss = evaluate(m, _ids(), ctx=8, batch=4, iters=2, device="cpu")
    assert isinstance(loss, float) and loss == loss and loss < 100, loss


# --- ablate ---------------------------------------------------------------------
def test_ablate_uses_the_same_evaluation_as_train():
    """Not "the numbers agree" — that would be false, because evaluation samples random batches.
    The claim worth pinning is that there is ONE implementation, so a fix in one is a fix in both."""
    from ira_ai import ablate as ablate_mod
    from ira_ai import train as train_mod
    assert ablate_mod.evaluate is train_mod.evaluate, "two evaluation functions again"


def test_two_evaluations_of_one_model_land_within_noise():
    """Evaluation is stochastic; the right assertion is tolerance, not equality."""
    torch.manual_seed(0)
    m = Model(Config(vocab=64, d=32, layers=1, heads=4, kv_heads=2, ctx=8))
    ids = _ids(2000)
    a = ablate_evaluate(m, ids, ctx=8, batch=4, iters=40)
    b = evaluate(m, ids, ctx=8, batch=4, iters=40, device="cpu")
    assert abs(a - b) < 0.15, (a, b)


# --- tools_web (offline) --------------------------------------------------------
def test_the_web_registry_exposes_named_tools():
    """Read the API that exists — ToolRegistry exposes `tools` and `catalogue`, not `names()`."""
    reg = tools_web.registry()
    names = [t.name for t in reg.tools.values()] if isinstance(reg.tools, dict) \
        else [t.name for t in reg.tools]
    assert names, "the web registry is empty"
    assert {"web_search", "instant_answer"} <= set(names), names


def test_a_bad_url_fails_cleanly_and_does_not_raise():
    r = tools_web._get_json("https://example.invalid/nothing.json")
    assert r.ok is False
    assert r.error and isinstance(r.error, str)


def test_an_empty_query_is_refused_before_it_reaches_the_network():
    for q in ("", "   ", None):
        r = tools_web.wikipedia(q)
        assert r.ok is False, (q, r)
        assert r.error and "empty" in r.error.lower(), (q, r.error)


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
