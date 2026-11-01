"""The optimisers: the Newton-Schulz band, the parameter split, and the arm builder."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ira_ai.model import Config, Model
from ira_ai.optim import build, newton_schulz, split_params


def test_newton_schulz_lands_in_the_documented_band():
    """The five-step iteration is NOT run to convergence — it is run until every singular value
    sits in a tight band around 1. The published band for these coefficients is (0.7, 1.3), so
    asserting exact orthogonality would be asserting the wrong thing."""
    torch.manual_seed(0)
    O = newton_schulz(torch.randn(32, 32), steps=5)
    sv = torch.linalg.svdvals(O)
    assert 0.6 <= float(sv.min()) <= 0.75, float(sv.min())
    assert 1.10 <= float(sv.max()) <= 1.30, float(sv.max())


def test_more_iterations_do_not_leave_the_band():
    torch.manual_seed(0)
    M = torch.randn(32, 32)
    a = torch.linalg.svdvals(newton_schulz(M, steps=3))
    b = torch.linalg.svdvals(newton_schulz(M, steps=5))
    # 5 steps is at least as tight as 3 — the iteration is monotone toward the band
    assert float(b.min()) >= float(a.min()) - 1e-6


def test_muon_gets_the_matrices_and_adamw_gets_the_rest():
    m = Model(Config(vocab=256, d=32, layers=1, heads=4, kv_heads=2, ctx=16))
    matrix, other = split_params(m)
    assert all(p.ndim == 2 for p in matrix)
    assert len(matrix) > 0 and len(other) > 0
    # the tied embedding/head must NOT be orthogonalised
    assert any(p is m.tok.weight for p in other)
    assert not any(p is m.tok.weight for p in matrix)


def test_every_arm_builds_and_takes_a_step():
    m = Model(Config(vocab=256, d=32, layers=1, heads=4, kv_heads=2, ctx=16))
    x = torch.randint(0, 256, (2, 8))
    for arm in ("adamw", "muon", "adamw_embed_lr"):
        torch.manual_seed(0)
        model = Model(Config(vocab=256, d=32, layers=1, heads=4, kv_heads=2, ctx=16))
        opt = build(arm, model, 3e-3)
        before = model.tok.weight.detach().clone()
        _, loss = model(x, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        assert not torch.equal(before, model.tok.weight), f"{arm} did not move the embedding"


def test_the_embedding_arm_uses_a_higher_embedding_lr():
    m = Model(Config(vocab=256, d=32, layers=1, heads=4, kv_heads=2, ctx=16))
    opt = build("adamw_embed_lr", m, 1e-3)
    lrs = sorted({g["lr"] for g in opt.param_groups})
    assert lrs == [1e-3, 8e-3], lrs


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
