"""The model's structural invariants. Run: python3 tests/test_model.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ira_ai.model import Config, Model

CFG = dict(vocab=256, d=32, layers=2, heads=4, kv_heads=2, ctx=16)


def test_forward_shapes():
    m = Model(Config(**CFG))
    x = torch.randint(0, 256, (2, 8))
    logits, loss = m(x, x)
    assert logits.shape == (2, 8, 256), logits.shape
    assert loss.item() > 0


def test_it_is_causal():
    """A token must not be able to see the future. Perturb the last position and check
    that every earlier position's logits are bit-identical."""
    torch.manual_seed(0)
    m = Model(Config(**CFG)).eval()
    x = torch.randint(0, 256, (1, 8))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 7) % 256
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(y)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-6), "the model looked into the future"
    assert not torch.allclose(a[0, -1], b[0, -1], atol=1e-6), "the last token had no effect at all"


def test_grouped_query_attention_actually_shares_kv():
    """kv_heads < heads must reduce parameters, not silently do nothing."""
    dense = Model(Config(**{**CFG, "kv_heads": 4}))
    gqa = Model(Config(**CFG))
    assert gqa.n_params() < dense.n_params(), (gqa.n_params(), dense.n_params())


def test_tied_embeddings_are_one_matrix():
    m = Model(Config(**CFG))
    assert m.tok.weight.shape == (256, 32)
    # the head is the embedding table, so there is no second vocab x d parameter block
    assert not any(p.shape == (256, 32) for n, p in m.named_parameters() if n != "tok.weight")


def test_rope_rotates_and_preserves_norm():
    """RoPE is a rotation: it must not change the length of the vector it acts on."""
    from ira_ai.model import apply_rope, rope_tables
    cos, sin = rope_tables(8, 8, 10_000.0)
    x = torch.randn(1, 2, 8, 8)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_generate_returns_the_requested_length():
    m = Model(Config(**CFG))
    out = m.generate(torch.zeros((1, 3), dtype=torch.long), max_new=5)
    assert out.shape == (1, 8)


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
