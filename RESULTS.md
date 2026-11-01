# Results — measured, not claimed

Every number here came out of a command in this repo. Raw output is quoted, including the
first attempt that failed.

## The bar, on the corpus

`data/pp.txt` — *Pride and Prejudice*, Project Gutenberg #1342, 738,046 characters, encoded as
738,046 byte tokens (train 590,446 / held 147,600, held drawn in 10 contiguous blocks across
the text).

```
uniform 5.5452   unigram 3.1463   bigram 2.4414   <-- the bar
```

A byte-level bigram — predict the next byte from the one before it — scores **2.4414**. That is
the number a model has to beat. The uniform floor (5.5452) is the number that flattered the
previous project for days.

## The model

`ira_ai/model.py`, 106,624 parameters: d=64, 2 layers, 4 query heads, 2 KV heads, ctx=64,
SwiGLU, RMSNorm, RoPE, per-head QK-norm, tied embeddings. AdamW, cosine schedule, 1200 steps,
batch 8, lr 6e-3. **123.5 s on 2 CPU cores.**

```
step     1  train 5.5537  held 5.5136  vs_bigram -3.0722  NO BETTER THAN UNIGRAM
step   300  train 2.2325  held 2.3028  vs_bigram +0.1386  USES CONTEXT
step   600  train 2.1055  held 2.0276  vs_bigram +0.4138  USES CONTEXT
step   900  train 1.8543  held 1.8317  vs_bigram +0.6097  USES CONTEXT
step  1200  train 1.8349  held 1.7661  vs_bigram +0.6753  USES CONTEXT

RESULT  model 1.8222  unigram 3.1463  bigram 2.4414
        vs_unigram +1.3241   vs_bigram +0.6192
        USES CONTEXT — It beats the bigram, so it is genuinely conditioning on its window.
        PASS: True
```

**The model beats the bigram by 0.6192 nats**, and beats the unigram by 1.32. It is small and
it is 1200 steps on one book, so this is a proof that the recipe and the measurement work —
not a claim that it is a good model.

## Why this matters against the old project

The committed unified checkpoint in `ira-unified-agent` scored **5.6396** against a bigram of
**2.5978** on its own held-out text: **3.04 nats worse than counting pairs**, while sitting
0.0023 nats above the uniform floor — which is why it read as "almost there" for days.

This model, on a different corpus and therefore not directly comparable in absolute loss, is on
the other side of the same bar by **+0.62**. The difference is not capacity: 106k parameters
against 754k in the first attempt, and against the old project's much larger checkpoint.

## The failures, kept

1. `torch.stack` on a list of Python ints — `TypeError`. Fixed by converting the dataset once.
2. Converting the dataset *inside* `get_batch` rebuilt a 590k-element tensor on every step and
   turned a 40-second run into a 295-second timeout. Fixed by converting once, after the
   baselines. The lesson is in a comment at the call site.
3. Using a tensor directly as a dict key in `bigram_loss` made every element its own key —
   590k keys — and raised `MemoryError`. Fixed by coercing to ints at the boundary.
4. A 500-step run at d=128 timed out at 295 s. The working configuration is smaller; the
   throughput ceiling of a 2-core pod is the real constraint on model size here, and it is
   recorded rather than worked around silently.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
curl -sL https://www.gutenberg.org/files/1342/1342-0.txt -o data/pp.txt
python3 -m ira_ai.train --text data/pp.txt --steps 1200 --eval-every 300 \
    --d 64 --layers 2 --heads 4 --kv-heads 2 --ctx 64 --batch 8 --lr 6e-3
bash run_tests.sh
```
