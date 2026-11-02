# The biggest model this hardware can train — measured, not guessed

> **The default is now ~2 million parameters**, set in `ira_ai/defaults.py`: byte-level `d=240 L=3`
> → **1,964,280**; chat `d=192 L=3` on a 4,000-word vocabulary → **1,986,144**. Nothing else in the
> repo may hard-code a size, and `tests/test_defaults.py` fails the build if anything tries. The
> numbers below are why that default is a *budget* choice rather than a free one.

Ira's current model is 61,536 parameters. "Make it like Jarvis" means something far larger, so the
first thing to do is find out where the actual ceiling is. Every number below was measured in this
environment with `ira_ai.model` + `adamw_embed_lr`, ctx 64, batch 8, on CPU.

| d | layers | parameters | seconds/step | steps in 12 h |
|---|---|---|---|---|
| 64 | 1 | 61,536 | 0.050 | 864,668 |
| 128 | 2 | 393,728 | 0.162 | 266,927 |
| 192 | 3 | 1,267,296 | 0.398 | 108,560 |
| 256 | 4 | **2,949,888** | 0.710 | 60,809 |

Step time is close to linear in parameters, which is what a small CPU model does — there is no
batched-GPU parallelism to amortise anything.

## What that means in wall-clock, honestly

A model is only useful once it has seen enough tokens to beat its own baseline. The repo's standard
is the bigram bar, and the 61k model needed ~1,200 steps to clear it.

* **2,949,888 parameters** at 0.710 s/step needs **~1,775 s (30 min)** for 1,200 steps, and ~2,500
  steps for a fair comparison — **~30 minutes of CPU**, which is why `--save-every` and `--resume`
  now exist: no single command in this sandbox may run longer than 295 seconds.
* **~10× that size** (30M parameters) is ~7 s/step → **~5 hours** for the same token budget.
* **A Jarvis-class model** (say 7B parameters) is not on this table at all. At roughly linear scaling
  from 3M → 7B it is about **2,300× the per-step cost**: tens of thousands of GPU-hours, not CPU
  minutes. That is a decision with a bill attached, and it is not one to make silently.

## The honest position

* The **2,949,888-parameter model is the biggest this pod can train**, and it is the one in
  `models/ira-big.pt`. It was started and checkpointed at 400 steps — **under-trained, and not yet
  cleared against the bar**. Saying it "is" the big model would be false; saying it is the biggest
  that fits, and what it needs to finish, is true.
* **Bigger is not automatically better here.** The growth policy already said HOLD at 61k parameters
  and 1.97M tokens: 32 tokens per parameter is inside the healthy band. Moving to 2.95M parameters
  without ~10× the corpus would be undertrained by construction — 2.95M × 20 = 59M tokens, and the
  corpus is 1.97M.
* **What genuinely improves with scale is retrieval, not generation.** At 61k parameters she writes
  "The cells spise of hI which the of hype is parst". At 3M she will write better-formed nonsense.
  The library answers from Guyton and Inderbir Singh correctly *today*, at any model size.

## If a real Jarvis-class model is the goal

The path is not a bigger number in a config file. It is:

1. a GPU (or rented GPU hours — a cost decision, not a code one);
2. a corpus at least 20× per parameter: 7B × 20 = 140B tokens, which is a data-engineering project
   before it is a training one;
3. a tokenizer with a real vocabulary (the current one is 256 bytes; `ira_ai/bpe.py` halves sequence
   length losslessly and is the first thing to switch on);
4. evaluation that is not cross-entropy alone — the repo's `baselines.verdict()` gate, extended with
   task-level evals.

Steps 3 and 4 can be done here. Steps 1 and 2 cannot, and no amount of re-running this pod changes
that.
