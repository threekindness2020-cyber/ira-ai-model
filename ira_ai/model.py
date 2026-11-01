"""A dense decoder-only language model, built from first principles.

Every component here is chosen for a reason that is written down, because the previous
project accumulated architecture that nobody could justify and then could not tell whether
it worked:

  RMSNorm        cheaper than LayerNorm (no mean), and the modern default.
  RoPE           relative positions, no learned table, extrapolates past training length.
  SwiGLU         better loss per parameter than GELU at the same width.
  GQA            fewer KV heads than query heads: a 2-8x smaller KV cache for a small
                 quality cost. Here `kv_heads < heads` is a config value, not a rewrite.
  per-head QK-norm applied BEFORE RoPE
                 removes attention-logit blow-up at depth; cheap and it makes a higher
                 learning rate survivable.
  tied embeddings
                 the output projection IS the input table. At small scale that is a whole
                 vocab x d matrix of parameters spent once instead of twice.

Deliberately absent: mixture-of-experts, state-space layers, differential attention. Each
is a multiplier on a working recipe, and this model has not yet cleared the bar in
`baselines.py`. `ira_ai/ablate.py` is where they get tried, once it has.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 256
    d: int = 128
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2
    ctx: int = 128
    mlp_mult: int = 4
    rope_theta: float = 10_000.0
    dropout: float = 0.0

    def __post_init__(self):
        assert self.d % self.heads == 0, "d must divide by heads"
        assert self.heads % self.kv_heads == 0, "heads must divide by kv_heads"

    @property
    def head_dim(self) -> int:
        return self.d // self.heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Normalise over the last axis only; the mean is deliberately not subtracted.
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_tables(ctx: int, head_dim: int, theta: float, device=None, dtype=None):
    """cos/sin of shape (ctx, head_dim) — computed once, cached by the caller."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(ctx, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)                      # (ctx, head_dim/2)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x, cos, sin):
    """Rotate adjacent pairs. x: (B, H, T, Dh)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.shape[-2]], sin[: x.shape[-2]]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.wq = nn.Linear(cfg.d, cfg.heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d, cfg.kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d, cfg.kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.heads * cfg.head_dim, cfg.d, bias=False)
        # QK-norm is per head and applied before RoPE, so the rotation sees a bounded vector.
        self.qn = RMSNorm(cfg.head_dim)
        self.kn = RMSNorm(cfg.head_dim)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h, kh, dh = self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim
        q = self.wq(x).view(B, T, h, dh).transpose(1, 2)
        k = self.wk(x).view(B, T, kh, dh).transpose(1, 2)
        v = self.wv(x).view(B, T, kh, dh).transpose(1, 2)
        q, k = self.qn(q), self.kn(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kh != h:                                   # grouped-query: share K/V across groups
            rep = h // kh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.cfg.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, h * dh))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        hidden = int(cfg.mlp_mult * cfg.d * 2 / 3)     # keeps the parameter count at ~mlp_mult*d^2
        self.w1 = nn.Linear(cfg.d, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.attn, self.mlp = Attention(cfg), SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d)
        cos, sin = rope_tables(cfg.ctx, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        # The head is tied to the embedding, so it is counted once.
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, mask=None):
        """`mask` selects which positions contribute to the loss.

        A chat model must be trained on its OWN turns only: if the user's words are in the loss,
        the model spends capacity learning to imitate the questions instead of answering them.
        Positions outside the mask are set to -100, which `cross_entropy` ignores.
        """
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        x = self.norm(x)
        logits = x @ self.tok.weight.T              # tied: the embedding table IS the head
        if targets is None:
            return logits, None
        if mask is not None:
            targets = targets.masked_fill(~mask.bool(), -100)
            if not bool((targets != -100).any()):
                return logits, torch.zeros((), dtype=logits.dtype, device=logits.device,
                                           requires_grad=True)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1),
                               ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new: int = 64, temperature: float = 0.8, top_k: int = 0):
        self.eval()
        for _ in range(max_new):
            window = idx[:, -self.cfg.ctx:]
            logits, _ = self(window)
            logits = logits[:, -1, :] / max(1e-6, temperature)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx
