"""Train the model and print all three numbers, every time.

    python3 -m ira_ai.train --text FILE --steps 600

The uniform floor and the bigram are printed beside the model's loss, because the previous
project reported a loss against the floor alone and a model three nats worse than a
frequency table looked like progress for days. The verdict is the last line.
"""
from __future__ import annotations

import argparse
import os
import math
import time

import torch

from . import baselines, defaults, optim, tokenizer
from .model import Config, Model
from .checkpoints import atomic_torch_save, safe_torch_load


def as_tensor(ids):
    """One conversion per dataset, not per batch: `torch.stack` needs tensors, and a list
    of python ints per window was the first thing that broke."""
    return ids if isinstance(ids, torch.Tensor) else torch.tensor(list(ids), dtype=torch.long)


def get_batch(ids, ctx, batch, device):
    ids = as_tensor(ids)
    if len(ids) <= ctx + 1:
        # NOT SystemExit. A helper that exits the process cannot be handled by its caller — and it
        # takes a whole test runner down with it, which is how this was found. main() may exit;
        # a library function raises.
        raise ValueError("text too short for the context length")
    ix = torch.randint(0, len(ids) - ctx - 1, (batch,)).tolist()
    x = torch.stack([ids[i:i + ctx] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + ctx] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, ids, ctx, batch, iters, device="cpu"):
    if iters < 1:
        raise ValueError("iters must be at least 1")
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(ids, ctx, batch, device)
        _, loss = model(x, y)
        total += float(loss)
    model.train()
    return total / iters


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=defaults.DEFAULT_MODEL["batch"])
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ctx", type=int, default=defaults.DEFAULT_MODEL["ctx"])
    ap.add_argument("--d", type=int, default=defaults.DEFAULT_MODEL["d"])
    ap.add_argument("--layers", type=int, default=defaults.DEFAULT_MODEL["layers"])
    ap.add_argument("--heads", type=int, default=defaults.DEFAULT_MODEL["heads"])
    ap.add_argument("--kv-heads", type=int, default=defaults.DEFAULT_MODEL["kv_heads"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", default="adamw_embed_lr",
                    choices=["adamw", "muon", "adamw_embed_lr"],
                    help="optimiser arm; the default is measured, see RESULTS.md")
    ap.add_argument("--out", default="")
    ap.add_argument("--save-every", type=int, default=0,
                    help="checkpoint every N steps so a long run can be resumed")
    ap.add_argument("--resume", default="", help="continue from this checkpoint")
    a = ap.parse_args(argv)

    if a.steps < 1 or a.batch < 1 or a.ctx < 2 or a.eval_every < 1:
        raise SystemExit("steps, batch and eval-every must be positive; ctx must be >= 2")
    if a.save_every < 0:
        raise SystemExit("save-every must be zero (disabled) or a positive integer")
    if not math.isfinite(a.lr) or a.lr <= 0:
        raise SystemExit("learning rate must be a finite positive number")

    torch.manual_seed(a.seed)
    device = "cpu"
    try:
        with open(a.text, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError as exc:
        raise SystemExit(f"could not read training text from {a.text}: {exc}") from exc
    ids_all = tokenizer.encode(text)
    train_ids, held_ids = baselines.split(ids_all)
    print(f"text {len(text):,} chars -> {len(ids_all):,} byte tokens "
          f"(train {len(train_ids):,} / held {len(held_ids):,})")

    base = {"uniform": baselines.uniform_loss(256),
            "unigram": baselines.unigram_loss(train_ids, held_ids, 256),
            "bigram": baselines.bigram_loss(train_ids, held_ids, 256)}
    print(f"uniform {base['uniform']:.4f}   unigram {base['unigram']:.4f}   "
          f"bigram {base['bigram']:.4f}   <-- the bar")

    # Convert ONCE, after the baselines: converting per batch rebuilt a 590k-element tensor
    # 500 times and turned a 40-second run into a timeout.
    train_ids, held_ids = as_tensor(train_ids), as_tensor(held_ids)

    cfg = Config(vocab=256, d=a.d, layers=a.layers, heads=a.heads, kv_heads=a.kv_heads, ctx=a.ctx)
    model = Model(cfg).to(device)
    print(f"model {model.n_params():,} params  (d={cfg.d} L={cfg.layers} H={cfg.heads} "
          f"KV={cfg.kv_heads} ctx={cfg.ctx})")

    # Default arm is `adamw_embed_lr`, and that is a MEASURED choice, not a preference.
    # 400 steps, same seed and data: adamw 2.4525 (-0.0111 vs bigram), muon 1.7235 (+0.7179) in
    # 90.5 s, adamw_embed_lr 1.9131 (+0.5283) in 41.0 s. Equal TIME instead of equal steps —
    # adamw_embed_lr at 880 steps in 81.6 s reaches 1.6646, beating Muon's 1.7235 in 90.5 s.
    # Muon wins on steps and loses on the clock, which is the bill on this pod.
    opt = optim.build(a.arm, model, a.lr)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    t0 = time.time()
    model.train()
    start_step = 0
    if a.resume:
        if not os.path.isfile(a.resume):
            raise SystemExit(f"resume checkpoint does not exist: {a.resume}")
        try:
            blob = safe_torch_load(a.resume, map_location="cpu")
        except Exception as exc:
            raise SystemExit(f"could not safely load checkpoint {a.resume}: {exc}") from exc
        saved_config = blob.get("config") if isinstance(blob, dict) else None
        if saved_config != cfg.__dict__:
            raise SystemExit(
                "checkpoint model configuration does not match the requested model; "
                f"saved={saved_config}, requested={cfg.__dict__}"
            )
        model.load_state_dict(blob["state_dict"])
        start_step = int(blob.get("step", 0))
        print(f"        resumed {a.resume} at step {start_step}")

    for step in range(start_step + 1, a.steps + 1):
        x, y = get_batch(train_ids, a.ctx, a.batch, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if a.save_every and step % a.save_every == 0 and a.out:
            parent = os.path.dirname(a.out)
            if parent:
                os.makedirs(parent, exist_ok=True)
            atomic_torch_save({"config": cfg.__dict__, "state_dict": model.state_dict(), "step": step},
                              a.out)
            print(f"        checkpoint at step {step} -> {a.out}")
        if step % a.eval_every == 0 or step == 1:
            held = evaluate(model, held_ids, a.ctx, a.batch, 20, device)
            v = baselines.verdict(held, base)
            print(f"step {step:>5}  train {loss.detach().item():.4f}  held {held:.4f}  "
                  f"vs_bigram {v['vs_bigram']:+.4f}  {v['state']}")

    final_step = max(start_step, a.steps)
    held = evaluate(model, held_ids, a.ctx, a.batch, 40, device)
    v = baselines.verdict(held, base)
    print(f"\n{time.time() - t0:.1f}s for {a.steps} steps")
    print(f"RESULT  model {v['model']:.4f}  unigram {v['unigram']:.4f}  bigram {v['bigram']:.4f}")
    print(f"        vs_unigram {v['vs_unigram']:+.4f}   vs_bigram {v['vs_bigram']:+.4f}")
    print(f"        {v['state']} — {v['says']}")
    print(f"        PASS: {v['pass']}")
    if a.out:
        # create the directory: saving to models/x.pt when models/ does not exist used to raise
        # after a full training run, which loses the run for the sake of one missing folder
        atomic_torch_save({"config": cfg.__dict__, "state_dict": model.state_dict(),
                           "step": final_step, "bar": v["bigram"]}, a.out)
        print(f"        saved {a.out} ({os.path.getsize(a.out):,} bytes)")
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
