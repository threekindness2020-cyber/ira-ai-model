"""A real chat model, trained here, from instruction-response data — not a stub.

WHAT MAKES A TINY MODEL ABLE TO ANSWER AT ALL, and it is not the architecture:

1. **A word-level vocabulary with special turn tokens.** Character-level output at this scale is
   mush; a word vocabulary plus `<user>` / `<assistant>` / `<end>` markers lets the model learn
   *turn structure*, which is most of what a chat model does at small size.
2. **A masked loss.** Only the assistant's tokens are trained on. If the user's words are in the
   loss, capacity is spent imitating questions instead of answering them.
3. **An honest bar.** Held-out cross-entropy on assistant tokens, reported against a word bigram
   over the same tokens. A loss without that number is unreadable — the same rule as the language
   model, for the same reason.

WHAT THIS WILL NOT BE. The published record on CPU-scale chat models is consistent: they learn
greetings, structure and short factual patterns, and they do not reason. One write-up of a
comparable attempt reports "the model could generate responses, they were incorrect". That is the
expected outcome and it will be reported as it comes, not smoothed.

WHY IT IS STILL WORTH BUILDING. A model that holds a turn and answers short questions from its
training distribution is a real component: it can be composed with the skills, with retrieval, and
with the composer that already works. A stub cannot be composed with anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import defaults
from .model import Config, Model
from . import optim
from .checkpoints import atomic_torch_save, safe_torch_load

PAD, UNK, USER, ASSIST, END = "<pad>", "<unk>", "<user>", "<assistant>", "<end>"
SPECIALS = [PAD, UNK, USER, ASSIST, END]


class ChatTokenizer:
    """Word level, built from the training text. No dependency, no download, reproducible."""

    def __init__(self, vocab):
        self.itos = list(vocab)
        if self.itos[:len(SPECIALS)] != SPECIALS:
            raise ValueError(f"vocabulary must begin with the reserved tokens: {SPECIALS}")
        if any(not isinstance(word, str) or not word for word in self.itos):
            raise ValueError("vocabulary entries must be non-empty strings")
        if len(set(self.itos)) != len(self.itos):
            raise ValueError("vocabulary contains duplicate tokens")
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, max_vocab: int = 8000, min_count: int = 2):
        if max_vocab < len(SPECIALS):
            raise ValueError(f"max_vocab must be at least {len(SPECIALS)}")
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        counts: dict = {}
        for t in texts:
            if not isinstance(t, str):
                raise TypeError("tokenizer input must contain strings")
            for w in cls.split(t):
                counts[w] = counts.get(w, 0) + 1
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                 if c >= min_count]
        return cls(SPECIALS + words[: max_vocab - len(SPECIALS)])

    @staticmethod
    def split(text: str):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def encode(self, text: str):
        return [self.stoi.get(w, self.stoi[UNK]) for w in self.split(text)]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            w = self.itos[int(i)] if 0 <= int(i) < len(self.itos) else UNK
            if w in SPECIALS:
                continue
            out.append(w)
        s = " ".join(out)
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
        return s.strip()

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump({"itos": self.itos}, handle, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("itos"), list):
            raise ValueError("tokenizer file must contain an 'itos' list")
        return cls(payload["itos"])

    def __len__(self):
        return len(self.itos)


def build_example(tok: ChatTokenizer, pair: dict, max_len: int = 128):
    """`<user> q <assistant> a <end>` with a mask over the assistant's tokens only."""
    if max_len < 5:
        raise ValueError("max_len must leave room for turn markers and at least one token")
    if not isinstance(pair, dict) or not isinstance(pair.get("i"), str) or not isinstance(pair.get("a"), str):
        raise ValueError("each training pair must contain string fields 'i' and 'a'")
    q = tok.encode(pair["i"])[: max_len // 3]
    a = tok.encode(pair["a"])[: max_len - len(q) - 4]
    ids = ([tok.stoi[USER]] + q + [tok.stoi[ASSIST]] + a + [tok.stoi[END]])
    mask = [0] * (1 + len(q) + 1) + [1] * (len(a) + 1)
    return ids, mask


def pack(examples, ctx: int):
    """Concatenate into a stream, then cut windows — so one example does not cost one forward."""
    if ctx < 1:
        raise ValueError("ctx must be a positive integer")
    ids, masks = [], []
    for e, m in examples:
        if len(e) != len(m):
            raise ValueError("each example must have one mask value per token")
        ids.extend(e)
        masks.extend(m)
    xs, ys, ms = [], [], []
    # The final legal start is len(ids) - ctx - 1 (inclusive).  The old stop
    # expression excluded it, and dropped the only window for ctx+1 tokens.
    for s in range(0, max(0, len(ids) - ctx), ctx):
        xs.append(ids[s:s + ctx])
        ys.append(ids[s + 1:s + 1 + ctx])
        ms.append(masks[s + 1:s + 1 + ctx])
    return xs, ys, ms


def make_tensors(packed, device="cpu"):
    xs, ys, ms = packed
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
            torch.tensor(ms, dtype=torch.float, device=device))


def bigram_bar(xs, ys, ms, vocab: int, k: float = 0.5) -> float:
    """Word bigram over the SAME assistant tokens. The number a chat model has to beat."""
    import collections
    if vocab < 1 or k <= 0:
        raise ValueError("vocab and smoothing k must be positive")
    if not (len(xs) == len(ys) == len(ms)):
        raise ValueError("inputs, targets and masks must contain the same number of windows")
    pairs = collections.defaultdict(collections.Counter)
    totals = collections.defaultdict(int)
    for x, y, m in zip(xs, ys, ms):
        if not (len(x) == len(y) == len(m)):
            raise ValueError("each input, target and mask window must have equal lengths")
        for previous, current, active in zip(x, y, m):
            # The input token at i predicts the target token at i.  Use the mask
            # for every position, including position zero, so this baseline covers
            # precisely the same assistant targets as the model's masked loss.
            if not bool(active):
                continue
            a, b = int(previous), int(current)
            pairs[a][b] += 1
            totals[a] += 1
    total, n = 0.0, 0
    for x, y, m in zip(xs, ys, ms):
        for previous, current, active in zip(x, y, m):
            if not bool(active):
                continue
            a, b = int(previous), int(current)
            total -= math.log((pairs[a].get(b, 0) + k) / (totals.get(a, 0) + k * vocab))
            n += 1
    if n == 0:
        raise ValueError("the held-out set contains no assistant targets for bigram evaluation")
    return total / n


@torch.no_grad()
def chat(model, tok: ChatTokenizer, question: str, max_new: int = 60,
         temperature: float = 0.8, top_k: int = 40) -> str:
    if max_new < 0:
        raise ValueError("max_new must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number")
    if top_k < 0:
        raise ValueError("top_k must be non-negative (0 disables filtering)")
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    model.eval()
    ids = [tok.stoi[USER]] + tok.encode(question)[:40] + [tok.stoi[ASSIST]]
    out = []
    for _ in range(max_new):
        window = torch.tensor([ids[-model.cfg.ctx:]], dtype=torch.long)
        logits, _ = model(window)
        logits = logits[0, -1] / max(1e-6, temperature)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = -float("inf")
        nxt = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
        if nxt == tok.stoi[END]:
            break
        ids.append(nxt)
        out.append(nxt)
    return tok.decode(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--ctx", type=int, default=defaults.DEFAULT_CHAT["ctx"])
    ap.add_argument("--batch", type=int, default=defaults.DEFAULT_CHAT["batch"])
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--d", type=int, default=defaults.DEFAULT_CHAT["d"])
    ap.add_argument("--layers", type=int, default=defaults.DEFAULT_CHAT["layers"])
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--arm", default="adamw_embed_lr")
    ap.add_argument("--out", default="data/chat/model.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=400)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    try:
        with open(a.pairs, encoding="utf-8") as handle:
            pairs_text = handle.read()
        pairs = json.loads(pairs_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"could not read training pairs from {a.pairs}: {exc}") from exc
    if not isinstance(pairs, list) or not pairs:
        raise SystemExit("training pairs must be a non-empty JSON list")
    if any(not isinstance(p, dict) or not isinstance(p.get("i"), str)
           or not isinstance(p.get("a"), str) for p in pairs):
        raise SystemExit("every pair must be an object with string fields 'i' and 'a'")
    if a.steps < 1 or a.batch < 1 or a.ctx < 2 or a.eval_every < 1 or a.save_every < 1:
        raise SystemExit("steps, batch, eval-every and save-every must be positive; ctx must be >= 2")
    if a.holdout < 1 or a.vocab < len(SPECIALS):
        raise SystemExit(f"holdout must be positive and vocab must be >= {len(SPECIALS)}")
    if not math.isfinite(a.lr) or a.lr <= 0:
        raise SystemExit("learning rate must be a finite positive number")
    # --holdout defaults to 400. On a corpus smaller than that it silently takes EVERYTHING for
    # held-out and leaves nothing to train on — which is how the first smoke run produced
    # "train windows 0" and still looked like it had started. Name the cause, not the symptom.
    if len(pairs) <= a.holdout + 10:
        raise SystemExit(
            f"{len(pairs)} pairs with --holdout {a.holdout} leaves {max(0, len(pairs) - a.holdout)} "
            f"for training. Use a smaller --holdout or fetch more pairs.")
    held_pairs, train_pairs = pairs[: a.holdout], pairs[a.holdout:]

    if a.resume and os.path.exists(a.resume):
        blob = safe_torch_load(a.resume, map_location="cpu")
        tok = ChatTokenizer(blob["itos"])
        model = Model(Config(**blob["config"]))
        model.load_state_dict(blob["state_dict"])
        print(f"resumed {a.resume} at step {blob.get('step', 0)}")
        step0 = int(blob.get("step", 0))
    else:
        tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in train_pairs], max_vocab=a.vocab)
        model = Model(Config(vocab=len(tok), d=a.d, layers=a.layers, heads=a.heads,
                             kv_heads=a.kv_heads, ctx=a.ctx))
        step0 = 0

    # Pack ONCE and cache it. Rebuilding the tokenizer and re-packing 21k pairs on every resume
    # cost ~90 s per run and pushed two 180-step runs past the sandbox cap before a single step
    # of training happened. The cache key includes everything that changes the packing.
    cache_spec = {
        "format": 2,
        "pairs_sha256": hashlib.sha256(pairs_text.encode("utf-8")).hexdigest(),
        "ctx": a.ctx,
        "holdout": a.holdout,
        "vocabulary": tok.itos,
    }
    key = hashlib.sha256(json.dumps(cache_spec, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    output_dir = os.path.dirname(a.out) or "."
    os.makedirs(output_dir, exist_ok=True)
    cache = os.path.join(output_dir, f"packed-{key}.pt")
    cache_hit = False
    if os.path.exists(cache):
        try:
            blob_p = safe_torch_load(cache, map_location="cpu")
            if blob_p.get("format") != cache_spec["format"]:
                raise ValueError("outdated packed-cache format")
            xtr, ytr, mtr = blob_p["xtr"], blob_p["ytr"], blob_p["mtr"]
            xho, yho, mho = blob_p["xho"], blob_p["yho"], blob_p["mho"]
            tr, ho = blob_p["tr"], blob_p["ho"]
            cache_hit = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"discarding invalid packed cache ({type(exc).__name__}: {exc})")
    if not cache_hit:
        tr = pack([build_example(tok, p, a.ctx) for p in train_pairs], a.ctx)
        ho = pack([build_example(tok, p, a.ctx) for p in held_pairs], a.ctx)
        xtr, ytr, mtr = make_tensors(tr)
        xho, yho, mho = make_tensors(ho)
        atomic_torch_save({"format": cache_spec["format"], "xtr": xtr, "ytr": ytr, "mtr": mtr,
                           "xho": xho, "yho": yho, "mho": mho, "tr": tr, "ho": ho}, cache)
    else:
        print(f"packed cache hit: {os.path.basename(cache)}")
    bar = bigram_bar(ho[0], ho[1], ho[2], len(tok))
    uni = math.log(len(tok))
    print(f"vocab {len(tok):,}  params {model.n_params():,}  train windows {len(xtr)}  "
          f"held windows {len(xho)}")

    # A run with no training windows trains on nothing, and the first version of this exited 0 after
    # printing "train windows 0". Silence is the worst possible outcome for a trainer: it looks like
    # a completed run. The corpus or the holdout is wrong, and that is a hard error.
    if len(xtr) == 0:
        raise SystemExit(
            f"no training windows: {len(train_pairs)} train pairs packed to zero at ctx={a.ctx}. "
            f"Lower --ctx, lower --holdout, or give it more pairs.")
    print(f"bar: uniform {uni:.4f}  word-bigram {bar:.4f}   <-- the bar")

    opt = optim.build(a.arm, model, a.lr)
    # On a RESUME there is no warmup: the model is already warm, and restarting the schedule
    # every chunk made each resume spike the loss (held 5.46 at step 180 -> 5.83 at step 450).
    # The LR decays over the CHUNK, from where it left off, not from zero.
    warm = 1 if step0 else max(1, 40)
    total = step0 + a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))

    model.train()
    t0 = time.time()
    for step in range(step0 + 1, step0 + a.steps + 1):
        ix = torch.randint(0, len(xtr), (a.batch,))
        x, y, m = xtr[ix], ytr[ix], mtr[ix]
        _, loss = model(x, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.save_every == 0:
            # Save DURING the run, not only at the end: a 295-second cap killed a 300-step run
            # and threw away every step of it. Progress that is not on disk is not progress.
            atomic_torch_save({"itos": tok.itos, "config": model.cfg.__dict__,
                               "state_dict": model.state_dict(), "step": step,
                               "bar": round(bar, 4)}, a.out)
        if step % a.eval_every == 0 or step == step0 + 1:
            model.eval()
            with torch.no_grad():
                tot, n = 0.0, 0
                for i in range(min(len(xho), 40)):
                    _, loss_i = model(xho[i:i + 1], yho[i:i + 1], mho[i:i + 1])
                    tot += float(loss_i)
                    n += 1
            held = tot / max(1, n)
            model.train()
            print(f"step {step:>5}  train {loss.detach().item():.4f}  held {held:.4f}  "
                  f"vs_bigram {bar - held:+.4f}  {(time.time() - t0):.0f}s")

    atomic_torch_save({"itos": tok.itos, "config": model.cfg.__dict__,
                       "state_dict": model.state_dict(), "step": step0 + a.steps,
                       "held": round(held, 4), "bar": round(bar, 4)}, a.out)
    print(f"\nsaved {a.out}  held {held:.4f}  bar {bar:.4f}  vs_bigram {bar - held:+.4f}")
    for q in ["Who are you?", "What is the capital of France?", "How do I boil an egg?"]:
        print(f"\nQ: {q}\nA: {chat(model, tok, q)[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
