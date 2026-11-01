"""A/B harness — one variable, same seed, same data, same steps, and the clock reported.

    python3 -m ira_ai.ablate --text data/pp.txt --steps 400 --arms adamw muon adamw_embed_lr

Every arm trains from an identical initialisation on an identical batch sequence and is scored on
the identical held-out slice, so a difference is the optimiser and nothing else.

TWO NUMBERS, ALWAYS. Sample efficiency (loss at equal steps) and wall-clock. The 2026 paired
benchmark on small models found Muon winning the first and losing the second on language, because
the orthogonalisation itself eats most of the training time. Reporting only the first would be
the kind of half-truth this repo exists to avoid — and on a 2-core pod the clock is the real bill.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from . import baselines, optim, tokenizer
from .model import Config, Model
from .train import as_tensor, get_batch


@torch.no_grad()
def evaluate(model, ids, ctx, batch, iters, device="cpu"):
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(ids, ctx, batch, device)
        _, loss = model(x, y)
        total += float(loss)
    model.train()
    return total / iters


def run_arm(arm, train_ids, held_ids, base, *, steps, ctx, batch, lr, seed, d, layers,
            heads, kv_heads):
    torch.manual_seed(seed)                       # identical init for every arm
    model = Model(Config(vocab=256, d=d, layers=layers, heads=heads, kv_heads=kv_heads, ctx=ctx))
    opt = optim.build(arm, model, lr)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    t0 = time.time()
    for _ in range(steps):
        x, y = get_batch(train_ids, ctx, batch, "cpu")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    wall = time.time() - t0
    held = evaluate(model, held_ids, ctx, batch, 40)
    v = baselines.verdict(held, base)
    return {"arm": arm, "held": round(held, 4), "vs_bigram": v["vs_bigram"],
            "pass": v["pass"], "state": v["state"], "wall_s": round(wall, 1),
            "steps_per_s": round(steps / wall, 2), "params": model.n_params()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--arms", nargs="+", default=["adamw", "muon", "adamw_embed_lr"])
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    text = open(a.text, encoding="utf-8", errors="replace").read()
    ids = tokenizer.encode(text)
    train_ids, held_ids = baselines.split(ids)
    train_ids, held_ids = as_tensor(train_ids), as_tensor(held_ids)
    base = {"uniform": baselines.uniform_loss(256),
            "unigram": baselines.unigram_loss(train_ids.tolist(), held_ids.tolist(), 256),
            "bigram": baselines.bigram_loss(train_ids.tolist(), held_ids.tolist(), 256)}
    print(f"bar: uniform {base['uniform']:.4f}  unigram {base['unigram']:.4f}  bigram {base['bigram']:.4f}")
    print(f"{a.steps} steps, seed {a.seed}, d={a.d} L={a.layers} ctx={a.ctx} batch={a.batch}\n")

    rows = []
    for arm in a.arms:
        r = run_arm(arm, train_ids, held_ids, base, steps=a.steps, ctx=a.ctx, batch=a.batch,
                    lr=a.lr, seed=a.seed, d=a.d, layers=a.layers, heads=a.heads,
                    kv_heads=a.kv_heads)
        rows.append(r)
        print(f"{arm:>16}  held {r['held']:.4f}  vs_bigram {r['vs_bigram']:+.4f}  "
              f"{r['wall_s']:>6.1f}s  {r['steps_per_s']:>5.2f} steps/s  {r['state']}")

    if len(rows) > 1:
        best_loss = min(rows, key=lambda r: r["held"])
        best_time = min(rows, key=lambda r: r["wall_s"])
        print(f"\nlowest loss at equal steps : {best_loss['arm']}")
        print(f"fastest to those steps     : {best_time['arm']}")
        if best_loss["arm"] != best_time["arm"]:
            print("they disagree — that is the finding, and it is why both columns are reported")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"bar": base, "rows": rows, "steps": a.steps, "seed": a.seed}, fh, indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
