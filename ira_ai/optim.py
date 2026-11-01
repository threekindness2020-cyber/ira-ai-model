"""Two optimisers, and the only reason to prefer one: it reaches a lower loss for the same bill.

**Muon** orthogonalises the momentum of each 2-D weight before stepping, so no single gradient
direction dominates the update. The orthogonalisation is a Newton-Schulz iteration rather than an
SVD, because an SVD per step per matrix is unaffordable:

    X0 = M / ||M||_F
    X_{k+1} = a·X_k + b·X_k(X_kᵀX_k) + c·X_k(X_kᵀX_k)²      with (a, b, c) = (3.4445, −4.7750, 2.0315)

and the step is scaled by `0.2 · sqrt(max(A, B))` so that Muon's update RMS lands in AdamW's usual
0.2–0.4 band — which is what lets it reuse an AdamW learning rate instead of needing its own sweep
(the Moonlight scaling result).

Everything that is not a 2-D matrix — embeddings, the tied head, RMSNorm gains — stays on AdamW,
because orthogonalisation is only defined for matrices.

WHY THIS FILE EXISTS AT ALL. Muon is the most-cited small-model win of the last two years, and the
literature is not unanimous about it: a 2026 paired benchmark on 17.7M–33.6M models found Muon
improves validation-loss AUC by 3.25–22.44 % at equal data, but that AdamW wins by 3.38–6.96 % in
*time-normalised* terms because the Muon call itself consumes 56–70 % of training time. Both halves
of that are testable here, and `ablate.py` tests both. A win on steps that loses on the clock is not
a win on a 2-core pod.
"""
from __future__ import annotations

import math

import torch


def newton_schulz(M: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the nearest orthogonal matrix to M, in `steps` cheap iterations."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = M
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    """Muon for 2-D weights; a built-in AdamW handles everything else."""

    def __init__(self, matrix_params, other_params, lr=3e-3, momentum=0.95, weight_decay=0.01,
                 ns_steps: int = 5, betas=(0.9, 0.95)):
        matrix_params = [p for p in matrix_params if p.requires_grad]
        other_params = [p for p in other_params if p.requires_grad]
        groups = [{"params": matrix_params, "use_muon": True},
                  {"params": other_params, "use_muon": False}]
        super().__init__(groups, defaults=dict(lr=lr, momentum=momentum,
                                               weight_decay=weight_decay))
        self.ns_steps = ns_steps
        self._adam = torch.optim.AdamW(other_params, lr=lr, betas=betas, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p))
                    buf.mul_(group["momentum"]).add_(p.grad)
                    upd = newton_schulz(buf, steps=self.ns_steps)
                    # RMS matching (Moonlight): 0.2 * sqrt(max(A, B)) puts the update in AdamW's band
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(upd * scale, alpha=-lr)
            # the AdamW half is stepped once, outside the loop, below
        self._adam.step()
        return loss


def split_params(model):
    """Muon takes the 2-D matrices; AdamW takes embeddings, the tied head and the norms."""
    matrix, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and name != "tok.weight":
            matrix.append(p)
        else:
            other.append(p)
    return matrix, other


def build(arm: str, model, lr: float, weight_decay: float = 0.01):
    """One place that maps an arm name to an optimiser, so the A/B cannot drift."""
    if arm == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                                 weight_decay=weight_decay)
    if arm == "muon":
        matrix, other = split_params(model)
        return Muon(matrix, other, lr=lr, weight_decay=weight_decay)
    if arm == "adamw_embed_lr":
        # muP's practical lesson (2026): under AdamW, most of the benefit comes from a FASTER
        # embedding learning rate. Tested separately because it is one line and costs nothing.
        emb = [model.tok.weight]
        rest = [p for n, p in model.named_parameters() if n != "tok.weight"]
        return torch.optim.AdamW([
            {"params": emb, "lr": lr * 8.0},
            {"params": rest, "lr": lr},
        ], betas=(0.9, 0.95), weight_decay=weight_decay)
    raise ValueError(f"unknown arm {arm}")
