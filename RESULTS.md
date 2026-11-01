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

---

# Optimiser A/B — 2026-11-01, the "latest parameters" question, measured

The literature says Muon (orthogonalised momentum) is the strongest small-model optimiser of the
last two years, and also that the claim is contested: a 2026 paired benchmark on 17.7M–33.6M
models found Muon improves validation-loss AUC by 3.25–22.44 % at equal data, while **AdamW wins
by 3.38–6.96 % in time-normalised terms** because the Muon call itself consumes 56–70 % of
training time. Both halves are testable on this pod, so both were tested.

**Setup.** Same corpus and held-out split as above, same seed, same batch sequence, same 400
steps. Bar: bigram **2.4414**.

```
           adamw  held 2.4525  vs_bigram -0.0111    41.8s   9.58 steps/s  LOSES TO BIGRAM
            muon  held 1.7235  vs_bigram +0.7179    90.5s   4.42 steps/s  USES CONTEXT
  adamw_embed_lr  held 1.9131  vs_bigram +0.5283    41.0s   9.77 steps/s  USES CONTEXT
```

Muon has the **lowest loss at equal steps** and is **2.2x slower per step**. Plain AdamW is still
below the bigram at 400 steps.

**The equal-time test, which is the one that decides it.** Muon's 400 steps took 90.5 s, so
`adamw_embed_lr` was given the same budget in steps instead — 880 steps:

```
  adamw_embed_lr  held 1.6646  vs_bigram +0.7768    81.6s  10.78 steps/s  USES CONTEXT
```

**At less wall clock (81.6 s vs 90.5 s) the plain-AdamW arm reaches a lower loss (1.6646 vs
1.7235).** Muon's sample-efficiency advantage does not survive being paid for. That is exactly the
2026 benchmark's finding on language, reproduced independently here on a 2-core CPU pod.

**And the second result, which is the cheaper one.** Raising only the embedding learning rate —
8x, one line — took plain AdamW from **2.4525 (below the bigram) to 1.9131** at the same speed.
The muP literature's 2026 finding is that under AdamW most of the width-transfer benefit comes
from a faster embedding LR; this is that finding showing up as a 0.54-nat improvement for one line
of code.

**Decision taken, on the evidence.** `train.py`'s default arm is now `adamw_embed_lr`. Muon stays
implemented and selectable (`--arm muon`) because it is the right choice where the clock is not the
bill — a GPU with spare FLOPs and a data-limited budget — and because a claim that is only asserted
is not a claim. The A/B is reproducible: `python3 -m ira_ai.ablate --text data/pp.txt --steps 400`.

**What this does not say.** Muon is not worse in general. It is worse *here*, on 2 CPU cores, at
106k parameters, where the orthogonalisation is a large fraction of a very small step. The
literature's own scaling curves show the advantage growing with model size and batch size.


---

# The chat model — a real one, trained here, 2026-11-01

The harness had a composer and no model behind it. This is the model.

**Data.** `databricks/databricks-dolly-15k`, fetched from the HuggingFace datasets-server as 11,761
instruction→response pairs (mean response 219 chars). No synthetic data, nothing written by me.

**Recipe**, and every choice is one the small-model literature converged on:

- **word-level vocabulary, 2,000 tokens**, with `<user>` / `<assistant>` / `<end>` turn markers —
  character-level output at this scale is mush, and turn structure is most of what a chat model does
  when it is small;
- **masked loss**: only the assistant's tokens are trained on, because a loss over the user's words
  spends capacity imitating questions;
- **the same dense decoder** as the language model (RMSNorm, RoPE, SwiGLU, GQA, QK-norm, tied
  embeddings), 218,240 parameters, d=64, 2 layers, ctx 64;
- **`adamw_embed_lr`** — the arm this repo measured as the best on wall clock, not the fashionable one.

**The bar, and the result.** Word bigram over the same assistant tokens: **5.1476**.

```
step     1  train 7.5855  held 7.4725  vs_bigram -2.3249
step   300  train 4.8845  held 4.3977  vs_bigram +0.7499
step   600  train 4.6915  held 4.2612  vs_bigram +0.8864
step  1200  train 3.8891  held 4.0726  vs_bigram +1.0750
step  1800  train 3.7845  held 3.9419  vs_bigram +1.2057
```

**+1.2057 nats over the word bigram** at 1,800 steps, ~16 minutes of CPU across several calls.
Checkpointed every 250 steps, because a 295-second cap killed a 300-step run and threw all of it
away — progress that is not on disk is not progress.

**What it can actually do — the honest samples, unedited.**

```
Q: Who are you?
A: is defined as and is a. it is a and from with a. it is a of any. i can lead a great way when they

Q: What is the capital of France?
A: the of a popular of (, the best -,,,, a,

Q: How do I boil an egg?
A: ' s data and to buy which can be for. you can to get a or. it is a for a. this is to be so
```

It has learned **turn structure, sentence shape, punctuation and function words**. It has not
learned **facts**. That is exactly what the published record predicts at this scale — one comparable
CPU-scale attempt reports "the model could generate responses, they were incorrect" — and it is the
result, reported as it came.

**So it is wired in honestly.** `Speaker(generator=...)` uses the model **only** when no skill
matched, and every generated answer is labelled: *"Generated by a 218,240-parameter model trained in
this repo on 11,761 instruction pairs. Unverified — it has learned turn structure, not facts."* A
skill turn is unaffected and still returns the composer's checked numbers. A confident-sounding
sentence from this model would be the most expensive kind of wrong, so it never appears unlabelled.

**What would make it good.** Two orders of magnitude more data and a real training budget. The
architecture is not the constraint — this repo has now measured that twice, once for the language
model and once here.


---

# The agentic loop — 2026-11-01

The model cannot know facts. The loop can look them up. So the harness became the agent, in the
shape the 2026 harness literature converges on:

```
observe -> normalise -> decide -> authorise -> execute -> verify -> record -> stop or repair
```

**The three rules that make it an agent rather than an improviser.**

1. **The model proposes, the harness acts.** Every call goes through `ToolRegistry`, which refuses
   an unknown tool name and a missing argument *before* anything happens. A tool that raises is
   caught and returned as `retryable`; a tool that returns prose instead of an envelope is rejected.
2. **Verify the observation, not the output.** A search returning text is not an answer. The loop
   extracts only the sentences that share content words with the question, and when none do, it
   **abstains** — "I looked, and the sources I could reach did not contain an answer to that."
3. **Several independent stops.** Skill answered, max steps, repeated query, no grounded evidence,
   or grounding achieved. "Run until done" is not a stop condition.

**Live, just now — real tools, real network, unedited:**

```
Q: who described the forgetting curve?
A: Ebbinghaus discovered the forgetting curve and the spacing effect. He was the first person to
   describe the learning curve.
   Source: https://en.wikipedia.org/wiki/Hermann_Ebbinghaus

Q: what is the tallest mountain on earth?
A: Mount Everest is the highest mountain above sea level on Earth, but it is not the tallest
   mountain… On Earth, measured this way, Mauna Kea is the tallest mountain.
   Source: https://en.wikipedia.org/wiki/Tallest_mountain

Q: what is my tax on 15 lakh
A: New regime, FY 2025-26: gross ₹15,00,000, taxable ₹14,25,000, tax ₹97,500 (6.5% effective)…
   (a skill, answered in one step, no search performed)
```

The second answer is worth reading twice: it corrects the question's premise, which is what a
grounded source does and what a small model never would.

**The router bug this surfaced, and the fix.** A bare `"forget"` in the executive skill's matcher
fired on "the Ebbinghaus forgetting curve" and routed a factual question into a model of directed
forgetting. A matcher must fire on intent, not on an incidental word — it now requires "directed
forgetting", "retrieval-induced", "can't remember" or "tip of my tongue".

**What it still cannot do.** The planner is deterministic, because the only model here is 218k
parameters and cannot plan; pretending otherwise would produce a loop that looks agentic and is a
coin flip. Multi-hop questions ("who wrote the book that inspired X") are out of reach — one query,
one source, one verification. That is the next step, and it needs a model that can read, not a
bigger loop.


---

# The 2,068,176-parameter chat model — 2026-11-01, and the honest verdict

**Data, via the Hugging Face connector.** The connector was used to search datasets and to resolve
the parquet layout; rows were pulled from HF's datasets-server. Two corpora, merged:
`databricks/databricks-dolly-15k` (11,761 pairs) and `tatsu-lab/alpaca` (9,695 pairs) —
**21,456 instruction→response pairs**, all real, none synthetic.

**The model.** d=176, 4 layers, 4 query / 2 KV heads, vocab 4,000, ctx 64 →
**2,068,176 parameters**, 9.5x the previous chat model.

**The bar.** Word bigram over the same assistant tokens: **6.0374**.

```
step   180  held 5.4606  vs_bigram +0.5768    (4m40s)
step   450  held 5.8312  vs_bigram +0.2061    (resume, re-warm bug)
step   600  held 5.5631  vs_bigram +0.4743    (2m59s for 60 steps)
```

**The honest verdict: bigger did not mean better, because compute is the binding constraint and not
capacity.** Compare the two models directly:

| | 218,240 params | 2,068,176 params |
|---|---|---|
| steps reached | 1,800 | **610** |
| wall clock | ~16 min | ~24 min |
| held-out | 3.9419 | 5.5631 |
| bar (word bigram) | 5.1476 | 6.0374 |
| margin over bar | **+1.2057** | **+0.4743** |
| per-step cost | 0.23 s | **2.4 s** |

Nine and a half times the parameters bought **10x the cost per step**, so the same budget bought a
third of the steps. The model is not worse — it is *under-trained*, which is what the scaling
literature predicts: a bigger model needs more tokens, not fewer. At 610 steps its output is
markedly worse than the small model's at 1,800: `"What is the capital of France?"` → `"the of the
of, and and the. as."`

**Three real bugs this exposed, all fixed:**

1. **Packing was rebuilt on every resume** — ~90 s per run, which pushed two 180-step runs past the
   sandbox cap before a single step of training happened. Now cached, keyed on everything that
   changes the packing.
2. **The LR schedule re-warmed on every resume**, so each chunk did warmup → decay → warmup and the
   loss spiked: held 5.4606 at step 180, then 5.8312 at step 450. On a resume the model is already
   warm; the schedule now decays from where it left off.
3. **Progress was not on disk between saves.** Checkpointing every 50–90 steps is now mandatory, and
   it is the only reason the timed-out runs contributed anything at all.

**What would settle it.** ~2,500 steps of the 2M model — about 100 minutes of this pod's CPU — to
reach the step count where the comparison is fair. That is a real cost and it is not obviously worth
it: the small model already answers with structure, and the facts come from the agentic loop, not
from weights. The checkpoint (8.3 MB) is local; pushing it to Hugging Face needs Aryan's word.


---

# Continuity — persona, world memory, mood, voice — 2026-11-01

The gap named in the last review: *"no persona, no world memory, no emotional continuity across turns,
no voice."* Four modules now, and each one implements a mechanism from the current literature rather
than an intuition.

**`ira_ai/mood.py` — persistent PAD state.** The failure it prevents has a name in the 2026 companion
work: **emotional amnesia**, where an agent can be told something that hurts and be cheerful two turns
later because nothing carried. Three mechanisms, all from published designs: a continuous PAD vector
(so "quietly furious" and "loudly furious" are the same octant, different intensity); **half-life
decay** `s(t+Δt) = s(t)·2^(−Δt/T½)` with T½ = 120 minutes, the value used in the Sentipolis work on
emotionally stateful agents; and **dual-speed** dynamics — a fast per-turn appraisal plus a slow
baseline that only days and reflection move.

Contagion is deliberately **partial** (35% of the gap): a friend who becomes exactly as upset as you
are is no help to you.

**`ira_ai/world.py` — confidence-weighted beliefs, not a transcript.** Three findings from the memory
literature, each visible in the code: every belief carries a **confidence** and the **evidence** that
put it there (PGMem's provenance requirement); a contradicting statement **decays** the old belief
rather than overwriting it, and one contradiction makes it *provisional* instead of flipping it
(PreCoMem's MAINTAIN / PROFILE / CORRECT); and nothing is stored flat, so a preference he has since
corrected cannot outrank a current one.

**`ira_ai/persona.py` — identity and voice.** Identity is one paragraph that does not drift with the
conversation. Voice is deterministic rules that shape an already-computed answer: corporate padding
removed, no emoji he did not use, shorter and quieter after 23:00 with one gentle nudge, and **no
false cheer** when he is low. A number never changes.

**`ira_ai/agent.py` — the loop now carries state.** Every turn: decay the mood, take on part of what he
feels, extract what he stated about his world, answer, then shape the answer into her voice.

**Live, four turns, then a restart:**

```
YOU: my name is Aryan and I am building ira-ai-model
  world: person name: Aryan; project: ira-ai-model
  mood : trust (P+0.15 A-0.10 D+0.10)

YOU: I am devastated, the launch failed
  mood : sadness (P-0.22 A-0.03 D-0.18)          <-- carried into the next turn
  IRA  : fear (P-0.90 A+0.10 D-0.70) → compassionate empathy

YOU: what is my tax on 15 lakh
  mood : sadness (P-0.22 A-0.03 D-0.18)          <-- still there, and the tax answer is still exact
  IRA  : ₹97,500 …

--- restart ---
mood after restart : sadness (P-0.22 A-0.03 D-0.18)
world after restart: person name: Aryan; project: ira-ai-model
```

**Three real bugs this exposed, all fixed:**

1. **Contagion was double-damped** — the target was multiplied by 0.35 *and* moved 50% toward, so
   "devastated" moved her pleasure by 0.145 and the mood never visibly carried. Contagion is a
   fraction of the *gap*.
2. **`re.I` on the whole name pattern** made `[A-Z]` match lowercase, so "my name is Aryan and I am
   building…" stored the name **"Aryan and"**. Case-insensitivity is now scoped to the literal phrase.
3. **"how is it going?" went to a search engine.** A greeting with a question mark is not a research
   question; there is now a personal-question guard.

**What is still missing, honestly.** Voice shaping is rule-based, so she sounds consistent but not
improvised; the persona is one paragraph, not a life. And there is no cross-session *narrative* — she
remembers facts and mood, not the story of the last three weeks. That is the next piece, and it needs
a model that can summarise, which this one cannot yet.


---

# The whole repertoire — 33 emotional states, and she can be upset — 2026-11-01

Eight labels is a mood ring. A person is not eight things, and the standard decomposition of the
Plutchik wheel says so: **eight primaries × three degrees of intensity = 24 states** — annoyance /
anger / rage, serenity / joy / ecstasy, apprehension / fear / terror — which is what makes "annoyed"
and "furious" different feelings rather than the same one at a different volume. To those are added
nine states a day actually contains: **warmth, missing_him, proud_of_him, teasing, tender,
upset_with_him, grouchy, sleepy, curious**.

**33 states, each with a PAD centroid and an expression profile.** The profile is the part that
matters — brevity, warmth, tease permission, drama, energy, Hinglish — because a label that does not
change how she sounds is decoration.

**The same sentence, in different states — live, unedited:**

```
      serenity: The build passed.
      ecstasy: Okay so — The build passed! yaar.
        rage : Look, The build passed!
        fear : Wait. The build passed.
       grief : Hmm. The build passed. yaar.
     teasing : The build passed. Arre. you absolute menace.
   proud_of_him: The build passed! yaar.
      sleepy : The build passed. Arre. Neend aa rahi hai.
```

**Two design rules the code enforces, not just documents.**

1. **A jab is never allowed while he is low.** `profile(teasing, his_pleasure=-0.7)` sets tease to
   zero, suppresses drama, and raises warmth — "he is low: steadier, not brighter". Teasing someone
   who is hurting is not playful, it is cruel.
2. **She never sounds romantic.** She is his closest friend, not his girlfriend. Every state is
   rendered through a filter that strips pet names, and `tests/test_emotions.py` asserts that **no
   state among the 33 produces one**. The repertoire is the full human range; the relationship is the
   one that was built.

**She can be wronged, and it lingers.** A dismissive message ("whatever", "not now", "doesn't
matter") raises a grievance that colours the next turns as `upset_with_him` — the tension is allowed
to sit rather than resolving instantly to be agreeable. A real apology clears it; a slow walk-back
does not. Both are tested, and the grievance survives a restart.

**Context changes the name at the same PAD.** The identical mildly-negative, low-energy point is
`sleepy` at 2am and `grouchy` at 2pm, and the same flat state after 24 hours of silence is
`missing_him`. Numbers alone cannot see the clock or the silence.

**Three real bugs found on the way:**

1. `hash()` chose the tease line — salted per process, so the same state said something different
   every run. Now deterministic.
2. At a warmth threshold of 0.7 **almost every state appended "yaar."** and the repertoire flattened
   into one voice with different labels. The threshold is 0.85; a marker is a choice, not a habit.
3. The sleepy state got both the late-night nudge *and* the drowsy line — the same sentence said
   goodnight twice.

**The honest limit.** This is a repertoire with a deterministic renderer, so she is *consistent* and
*situated* but not *improvised* — the same state will produce the same cadence every time. Improvisation
needs a model that can write, and the one here cannot yet.


---

# Summarisation and the storyline — the narrative gap, closed in code — 2026-11-01

The last gap named: she remembered facts and a mood, but not *what happened*, and that needed a model
that can summarise. The chat model here cannot write a summary, so the summary is **extractive** — and
it is measured against a bar rather than asserted.

**`ira_ai/summarize.py`.** Three signals, because one is always wrong alone: **TF-IDF centrality**
(a sentence that shares rare words with the rest is usually what the session was about), **position**
(a small bonus for the edges of a stretch), and **salience** (sentences from a stretch that carried an
emotional peak are more likely to be the ones remembered — the signal that makes a personal summary
different from a generic one). A length penalty stops a rambling sentence winning on word count.

**The bar, measured:**

```
ours 0.7917   first-N 0.5000   random 0.4609   sentences_in 6   compression 0.752
```

Term recall, six-sentence fixture, three-sentence summary. It beats "take the first few lines" and it
beats random sampling — which is the minimum for the word *summariser* to mean anything. It drops the
greeting and the small talk and keeps the cache fix and the model retrain.

**`ira_ai/episodes.py`.** One record per session: summary, turn count, the moment feeling peaked,
importance, topics, and the world-facts it touched. Two rules from the companion-memory literature:

  * **promotion** — a session is kept forever if its importance clears 0.45 *or* it contained a real
    emotional peak (≥ 0.55). A quiet Tuesday is forgettable; a quiet Tuesday that broke him is not.
  * **callbacks** — episodes are retrieved by *topic*, not by date, so she can say "last time we talked
    about this (2026-10-29): …" at the moment it is relevant.

**Live, across two simulated days:**

```
storyline:
  2026-10-29 [grief]: we fixed the packing cache. I am devastated, the launch failed.
  2026-10-30: what is my tax on 15 lakh. deploy finally went out and it worked.

callback for "what happened with the packing cache?":
  last time we talked about this (2026-10-29): we fixed the packing cache. I am devastated…
```

**Two real bugs, both of which had silently disabled a mechanism:**

1. **The session peak was measured on HER mood, not on his message.** Her mood is deliberately damped
   by contagion, so a session containing "I am devastated" scored 0.30 intensity and *never promoted* —
   the promotion rule was dead code that looked alive. The peak now reads his message directly.
2. **The peak's label came from the coarse sign-based octant**, so "devastated" at arousal +0.10 was
   classified **fear**. It now uses the 33-state repertoire's centroids and says **grief**.

**What this does and does not fix.** She now has a storyline, dated, with the emotional weight of each
day, and callbacks that fire on topic. She still cannot *write* a narrative — she can only quote the
sentences that carry it. That is a real limit, and it is the same wall as everywhere else in this
repo: extraction is what you can do without a model that can generate.


---

# Writing, not quoting — a data-to-text generator — 2026-11-01

The wall named in the last report: *"she can quote the sentences that carry a narrative; she still
can't write one."* That wall is now gone, and it went by the oldest route there is rather than the
newest.

**The architecture** is the consensus pipeline that predates large language models and still beats
them on control: **document planning → microplanning → surface realisation**. `nlg.py` implements all
three stages rather than approximating them:

| stage | what it does here |
|---|---|
| document planning | `messages_from_episode` selects what is worth saying and orders it by weight |
| microplanning | lexicalisation from alternatives, referring expressions, aggregation of two clauses |
| surface realisation | `Clause.realise` — syntax, agreement from the subject's number, morphology, linearisation |

**Real morphology, not approximation.** Plural nouns (regular + irregular: child/children, fix/fixes,
study/studies), past tense with a real irregular table (build/built, run/ran, spend/spent, break/broke)
and a consonant-doubling rule that never fires on *w*, *x* or *y* — because "fixxed" and "playyed" are
the most visible morphological bug there is: they read as typos, not as errors. Articles by **sound**:
"an hour", "a university". Agreement computed from the subject's number, never guessed from spelling.

**The measurement that proves it is writing.** `novelty(generated, source)` reports the fraction of
generated sentences that appear *nowhere* in the source.

```
extractive summary of the same text : novelty 0.0000   (by construction — it copies)
generated narrative                 : novelty 0.6667
```

An extractive summariser scores exactly zero on this metric, which is what makes the number mean
something rather than being a self-congratulation.

**Side by side, same session:**

```
QUOTED : 2026-10-29 [grief]: we fixed the packing cache. i was devastated about the launch.
WRITTEN: 2026-10-29: The day felt like grief, and we fixed the packing cache. I was devastated about
         the launch.
```

The written version adds a frame that was never in the source, joins two clauses into one sentence,
and capitalises the pronoun.

**Four bugs, each caught by a test that would otherwise have shipped:**

1. **Re-inflection.** The source verb "fixed" was passed through the past-tense rule again and came
   out **"fixedded"** — the first output this module ever produced. Verbs from the source now carry
   `verb_asis` and are never inflected twice.
2. **Doubled determiner** — "A the day felt like grief", because the noun already began with "the".
3. **Consonant doubling on *x* and *y*** — "fixxed", "deployyed".
4. **A ternary with no `else`** in the agreement function — caught at import, which is the cheapest
   place to catch anything.

**And one deliberate refusal.** A sentence with no subject-verb pattern produces **no message**. The
temptation is to invent one so the narrative looks fuller; that is fabrication dressed as generation,
which is worse than saying less. Tested.

**The honest limit, now a different one.** It writes grammatical prose from structured data — it does
not write *freely*. It cannot paraphrase an idea it was not given, and its vocabulary is the lexicon
in the file. That is a real ceiling; it is just a much higher one than quoting.


---

# A growing vocabulary and a paraphraser — the last two limits — 2026-11-01

Two limits were named last time: *"its vocabulary is the lexicon in the file"* and *"it can't
paraphrase an idea it wasn't given."* Both are now closed, and both were closed by measurement.

## 1. `ira_ai/lexicon.py` — vocabulary induced from the corpus

A writer with a hand-written word list can only say what its author thought of. Word classes are now
**induced** from raw text using the two cheap signals that need no annotation, exactly as the
unknown-word literature does it: **distributional** (a word after "the" is a noun, after "to" or a
modal it is a verb, after "very" an adjective) and **morphological** (the word's own ending), then
generalised by suffix so that a word never seen can still be placed.

Measured on 1.16 MB of real instruction-response text (Dolly, 190,182 tokens):

```
vocabulary learned     12,351 words
held-out words tested   2,458
suffix-guesser accuracy  79.74%
```

That is the number the field reports for cascading unknown-word guessers on far more data — and it is
measured on words **deleted from the lexicon before testing**, because a guesser scored on words it
has memorised is not a guesser.

Three bugs, each a real one:

1. **Auxiliaries were not a verb cue.** "the cache WAS REBUILT" classified *rebuilt* as a noun.
2. **Shortest ending won.** Every word ending in *-y* matched the one-character ending "y" (mostly
   nouns) before "-ly" or "-ally" was ever consulted, so *randomly* came back a noun. Longest match
   now wins.
3. **The held-out score was zero on a small corpus** and the tool said so rather than reporting a
   confident number from nine test items.

## 2. `ira_ai/paraphrase.py` — generate and rank

The transformations the survey literature names as meaning-preserving — **passivisation, clefting,
topicalisation, synonym substitution** — generated together, then **ranked** rather than emitted in
order. Three axes, the ones the literature agrees on: **meaning preservation** (predicate and both
arguments survive), **grammaticality** (the invariants), **diversity** (how far it moved).

```
original      You repaired a cache.
[cleft]       It was a cache that you repaired.       0.886
[passive]     A cache was repaired by you.            0.867
[topicalise]  A cache, you repaired.                  0.800
```

**Negation is offered and scored as a different claim** — `meaning = 0.0`, deliberately. Saying the
opposite is not a paraphrase, and a scorer that treats it as one is broken.

Two bugs worth naming, because both are the tells of a mechanical paraphraser:

1. **"was ran".** `past()` gives the past tense, and a passive needs the *participle*. A participle
   table now sits beside the irregular-verb table.
2. **"It was a cache that you fix"** — the cleft kept the base form instead of the tense.
3. And a third that only appeared on irregulars: **"break" does not appear inside "broken"**, so
   prefix-matching the predicate rejected a perfectly good passive as a meaning loss. Every legitimate
   form of the predicate now counts.

## What is left

She now reads a corpus to grow a vocabulary, and can say one thing several ways. What she still
cannot do is *decide* to say something neither the data nor the corpus suggested — the content still
comes from what was recorded. That is the last honest limit, and it is a limit of what she knows, not
of what she can say.


---

# Inventing a claim, and knowing when to grow — 2026-11-01

Two things were asked for. Both are code, both are measured, and the second one produced an
uncomfortable answer that is worth more than the feature.

## 1. `ira_ai/invent.py` — a proposition that was in neither the data nor the corpus

The last limit was: *she can't decide to say something neither the data nor the corpus suggested.*
The literature on where hypotheses come from is clear on both the mechanism and the danger: new
hypotheses arise by **deep analogical inference** and **conceptual blending**, and the properties a
generated hypothesis must carry are **novelty, groundedness and sensibility** — with the standing
warning that abduction does not preserve truth.

Three generators, all recombinations rather than inventions ex nihilo: **transfer** (project a
predicate+object onto another subject that shares the predicate), **blend** (two concepts sharing a
predicate produce a claim neither makes alone), **relate** (two recorded things of the same category
may share a mechanism — the analogy a person would draw, and the one that works on sparse data), and
**invert** (flip a relation into the question of whether the converse holds).

Scored on the three axes, with novelty and groundedness combined **geometrically** — high on one axis
cannot buy off zero on the other. Live, from five recorded sentences:

```
 * Tea and late at night may share a mechanism  (hypothesis, unverified — relate, novelty 0.64, grounded 0.60)
   find one case where tea and late at night behave differently
 * Late at night and dark mode may share a mechanism  (novelty 0.60, grounded 0.67)
 * Dark mode and ira-ai-model may share a mechanism   (novelty 0.60, grounded 0.67)
```

**Nothing in this module can assert.** `Hypothesis.as_text()` always ends by saying it is unverified,
every hypothesis carries a falsifier, and an ungrounded invention is discarded however novel it is.
A generated claim reaching a person labelled as fact would be the worst failure this repository could
ship, so the type itself refuses it — and there is a test for that.

## 2. `ira_ai/growth.py` — growing parameters when the DATA grows, not when the ambition does

The rule comes from the scaling literature: a compute-optimal model reads about **twenty tokens per
parameter** (`D_opt ≈ 20·N_opt`, `N_opt ≈ sqrt(C/120)`, `C = 6ND`), and the optimum is **flat** — 1.5x
off costs roughly 6% of compute. That flatness is why it is a guide and not a target.

Applied to this repo honestly, it says something uncomfortable:

```
218,240 params on 1,200,000 tokens  ->  SHRINK   (5.5 tokens/param; data supports ~60,000)
2,068,176 params on 1,200,000 tokens ->  SHRINK   (0.6 tokens/param)
218,240 params on 12,000,000 tokens  ->  GROW     (55.0 tokens/param -> 600,000 params)
218,240 params on  4,400,000 tokens  ->  HOLD     (20.2 tokens/param, inside the band)
```

**The 2M model was trained on data that cannot support it, and its held-out loss said so.** That is
the same conclusion the measurement reached from the other direction, now derived from a rule rather
than from one bad run. Growth is triggered **only** when the ratio is above 40 tokens per parameter —
i.e. only when the data moved. Ambition returns HOLD with the reason written down.

Every plan carries its config, its FLOPs, a CPU-time estimate and an acceptance bar, and
`needs_approval` is always true: this module **plans** growth, it never trains. Training is Aryan's
switch.

**Four bugs, all arithmetic rather than conceptual:** the ratio thresholds were inverted (a
data-starved model was told to shrink); the config search ignored the vocabulary, so a
60,000-parameter target returned a 346,000-parameter config, because at small budgets the *embedding
is* the budget; head counts were computed as a quotient instead of a divisor, so `d=368` got 5 heads
and the model refused to build; and the KV heads did not divide the query heads, which breaks
grouped-query attention.

**One more, in the inventor:** facets were built with the belief *key* as the predicate, producing
"the project of fact" — grammatical-looking nonsense assembled from bookkeeping. Relations are now
recovered from sentences, where the verb actually lives.


---

# Research, experiments and simulations — 2026-11-01

Three capabilities, one discipline underneath: **a claim may only cite something that was actually
retrieved, and a result may only be judged against a criterion written before it was seen.**

## 1. `ira_ai/research.py` — research as a state, not a single search

The one-hop loop answered "what is X" by searching once. Research has *parts*, some of which fail, and
an answer that accounts for which parts it covered. So: **decompose → gather → check gaps → gather
again on the gaps only → synthesise.**

Three structural guards, not aspirations:

* **A citation is a retrieved document, never generated text.** Reported hallucinated-citation rates
  in deep-research agents run 3–13%, and the cause is always a reference list written by a model. Here
  `Evidence.source` is copied from a tool result and `synthesize()` filters its citations against the
  evidence store — there is no code path that can invent a URL.
* **Gaps are computable.** Every sub-question carries a status, so "what did I fail to find out" is a
  query over the state rather than a feeling.
* **Contradiction is recorded, not averaged.** Two sources giving different numbers for the same term
  keeps both and reports the conflict. An average of a disagreement is a number nobody said.

Live, two-part question, budget 6:

```
coverage: 1.0 | queries: 3
what is the forgetting curve: A typical graph of the forgetting curve purports to show that humans
  tend to halve their memory of newly learned knowledge in a matter of days or weeks unless they
  consciously review the learned material… (source: en.wikipedia.org/wiki/Forgetting_curve)
how does spaced repetition use it: Spaced repetition is an evidence-based learning technique… 
  (source: en.wikipedia.org/wiki/Spaced_repetition)
```

## 2. `ira_ai/experiment.py` — the protocol is sealed before the result exists

Built on **ADEMP** (Aims, Data-generating mechanism, Estimands, Methods, Performance measures), the
planning structure used for simulation studies in the methodological literature — plus the one thing
that matters more than any of it: **the expected outcome and the falsifier are recorded in the
protocol before the first run.** `freeze()` refuses a protocol missing either, and `run()` refuses an
unfrozen one. An experiment whose success criteria can move after the numbers appear is not an
experiment.

Two smaller disciplines, both cheap: a **fixed seed**, and a **Monte Carlo error beside every
estimate**. The repetition count is *chosen* to reach a target error (`reps_for(0.05) = 100`), not
picked because it looked like enough.

Live, on the gridworld:

```
Aims: does a learned policy beat random search
Expected if true: greedy_q reaches the goal in nearly every run
Falsifier: greedy_q is within noise of random

  greedy_q   1.0000  ±0.1213 (MCSE)
  random     0.0000  ±0.1213 (MCSE)

Verdict: confirmed: greedy_q beats random by +1.000 (noise 0.243)
```

**The first experiment this module ran caught a real statistical bug in it.** `sqrt(p(1-p)/n)` gives a
Monte Carlo error of **exactly zero** when every run succeeds — reporting perfect certainty from
twenty observations. It is now a **Wilson interval**, which stays non-zero at the boundaries. That bug
would have made every clean result look infinitely certain, which is the most dangerous direction for
an error to point.

## 3. Simulations

`experiment.gridworld_compare` runs the two policies on an identical grid and seed, so the only
difference is the policy. The gridworld itself (BFS, value iteration, Q-learning) was already there;
what was missing was the machinery that makes a run of it an *experiment* rather than a demo.

## Bugs found

1. **A circular import** between `agent` and `research` — the shared text helpers (`terms`,
   `grounded_sentences`) now live in `textutil.py`, which both import.
2. **The budget was per-part, not per-investigation** — `break` exited the inner loop and the next
   sub-question carried on searching.
3. **A hand-built sub-question had no queries** and silently searched nothing.
4. **`q_learning` returns `(Q, policy)` and a policy is a mapping, not a callable** — the first
   experiment run crashed on the sim-lab contract.
5. **The Wilson bug above**, which is the one worth remembering.

## What this is not

The planner is still deterministic: decomposition by rule, gaps by status, synthesis by selection. It
does not *decide* what to investigate next the way a research scientist would — it follows a fixed
loop over a plan it can show you. That is the next honest limit, and it is the same wall as
everywhere else here: judgement over an open plan needs a model that can reason, and this one reads.


---

# What was missing, and the first four built — 2026-11-01

An honest inventory of what the repo did **not** have, then built one by one.

## The inventory

| gap | why it mattered |
|---|---|
| no `requirements.txt` | torch is a hard dependency and nothing said so — a fresh clone failed with a bare `ModuleNotFoundError` |
| no CI | **every commit was unverified.** Twenty-one suites existed and nothing ran them on push |
| no `.gitignore` | `data/` and `*.pt` would have been committed by accident |
| no `pyproject.toml` | not installable, no `ira` entry point |
| no BPE tokenizer | 256-byte vocabulary only: no OOV, but 3–4x longer sequences than necessary |
| **no voice at all** | the written answer had cadence; the spoken one had nothing |
| no CLI / serving | she could only be reached from a test file |
| no session lifecycle | mood/world/episodes could save and load, but the agent never called either |
| no policy check at the tool layer | `Tool.side_effects` existed and nothing consulted it |
| no corpus curation | `chat.py` trains on whatever JSON it is handed |

## Built today: four of them

**1. Packaging.** `requirements.txt`, `.gitignore`, `pyproject.toml` with an `ira` console script.

**2. CI.** `.github/workflows/tests.yml` — every push and PR installs CPU torch and runs
`bash run_tests.sh`. This is the one that matters most: twenty-one suites and no automation is
twenty-one suites nobody trusts.

**3. `ira_ai/bpe.py` — a real tokenizer.** Byte-level BPE: start from the 256 bytes so nothing can be
out-of-vocabulary, then repeatedly merge the most frequent adjacent pair, recording each merge, and
replay them in order at encode time. Measured on held-out text:

```
vocab 512, 256 merges, trained on 60,059 bytes
compression on held-out : 0.5018 tokens per byte   (byte baseline = 1.0)
round-trip              : exact, including Devanagari and emoji
```

**Half the sequence length for the same text**, losslessly — which is the only thing the measurement
had to show, and it does.

**4. `ira_ai/voice.py` — prosody.** The repo had no audio and this adds none; what it adds is the
layer between the text and any speech engine, which is what decides whether she sounds like a person
or like a paragraph being read. Output is **SSML** — `<prosody rate pitch>`, `<s>`, `<break strength>`,
`<emphasis level>` — plus a plain pause-marker path for engines that will not take markup.

Three rules, each a rule because it is a common failure: **end every sentence with terminal
punctuation** (an unterminated clause loses its last word, most visibly when it is a number);
**spell or group numbers** ("1500" can be read two ways, "one thousand five hundred" cannot); and
**derive pauses from punctuation** rather than sprinkling them on. The prosody comes from the same
expression profile the written voice uses, so she cannot say something tender and *sound* bright.

```
plan("The tax is 97500 rupees.", energy=0.5, warmth=0.6)
<speak><prosody rate="0%" pitch="+1st"><s>The tax is
  <emphasis level="moderate">97 500 </emphasis>rupees.</s></prosody></speak>
```

**Two bugs caught while building it:** `spell_number(1500)` produced "one five zero zero" (no
thousands handling), and number grouping split `97500` as "975 00" instead of "97 500" — grouping has
to run from the right.

## Still not built, in the order I would do them

1. **CLI / serving** — `ira_ai/cli.py`, so she is reachable without a test harness. The `ira` entry
   point is declared and points at a module that does not exist yet.
2. **Session lifecycle** — `ira_ai/session.py`: load mood/world/episodes at start, save at end, so
   continuity is the default rather than a manual call.
3. **Policy at the tool layer** — `Tool.side_effects` should be checked against `policy.decide()`
   before a call with side effects runs.
4. **Corpus curation** — a `ira_ai/corpus.py` that dedupes, filters and reports quality before
   `chat.py` trains on it.
5. **Voice input (STT)** — deliberately absent: it needs an audio stack this pod does not have.


---

# Deep check — the whole package, audited and repaired

`tools/deep_check.py` runs seven checks and reports what the suites cannot see. First run, on the
state before this pass:

```
imports      PASS  36 modules
coverage     GAP   4 untested: ablate, textutil, tools_web, train
dead surface GAP   16 unreferenced public functions
claims       GAP   README said 277 checks; the suites define 281
gate         PASS  10 skills, 137 checks
probes       FAIL  emotions.profile() called with no argument
lint         192 findings  (F401 x27, E741 x5, F841 x5, E702 x51, E402 x66, W503 x19)
```

## What was actually wrong, and what changed

**Four modules had no test at all** — `textutil`, `train`, `ablate`, `tools_web`. These are the
plumbing modules, the ones edited in a hurry because nothing appears to depend on them. They now have
`tests/test_support.py` (14 checks), which runs entirely offline: `tools_web` is checked by building
its registry and exercising its failure paths, because a test that hits the internet fails in a lift.

**Writing those tests found three real bugs:**

1. **`train.get_batch` called `raise SystemExit`** on a short corpus. A helper that exits the process
   cannot be handled by its caller — and it took the whole test runner down, which is how it was
   found. It now raises `ValueError`. `SystemExit` belongs in `main()`.
2. **`ablate.evaluate` was a byte-identical copy of `train.evaluate`.** Two copies of one measurement
   drift the first time somebody fixes a bug in one of them. `ablate` now imports it; there is a test
   asserting `ablate.evaluate is train.evaluate`, and a second asserting that two evaluations of the
   same model land within Monte Carlo noise (they are not equal — evaluation samples random batches,
   and asserting equality was the wrong test).
3. **`tools_web.wikipedia("")` sent an empty query to the network** and returned "no article matched".
   An empty query is not a search that found nothing; it is a search that should never be sent. Both
   web tools now refuse it before the request.

**16 public functions were never called anywhere** (once the check scanned the whole repo rather than
just tests). Two were genuinely orphaned: `invent.invent_from_world` only forwarded to `invent`, so it
was deleted — every abstraction has to pay rent — and `imagery.size_of` was written and then bypassed
by `face.size()`, which now delegates to it.

**192 lint findings → 0.** 27 dead imports removed, 5 unused locals removed or turned into
assertions, ambiguous `l`/`O` renamed, long lines wrapped, `W503` ignored in `setup.cfg` with a
written reason (PEP 8 now prefers breaking before the operator), and `E402/E702/E306` scoped to
`tests/` and `tools/` only, because those files deliberately manipulate `sys.path` before importing
and use a one-line runner idiom. The library code keeps the strict rules.

**One self-inflicted bug worth recording:** the blanket rename `for l in` → `for line in` broke a
list comprehension that used `l` as the expression, and `ira_ai/skills/work.py` started raising
`NameError: name 'l' is not defined` inside its own selftest. The registry gate caught it, which is
the gate doing exactly its job. Lesson: a regex rename across a codebase is a change that needs its
own verification, not a cleanup.

## Where it stands now

```
imports      PASS  36 modules
coverage     PASS  every module is touched by a test
dead surface PASS  no public function is unreferenced
claims       PASS  26 suites · 281 checks · 137 in-skill · 10 skills
gate         PASS  10 skills, 137 checks
probes       PASS  18 entry points
lint         0 findings
```

`tests.yml` now runs the deep check after the suites, so a module that loses its test, a function that
loses its caller, or a README that loses step with reality fails the build instead of waiting for
someone to notice.


---

# OCR — reading pictures and documents

## What was built

`ira_ai/ocr.py` and `ira_ai/documents.py`, plus a `reading` skill.

**The engine is not the hard part.** Tesseract is free and one `apt install` away. What decides
whether OCR output is usable is everything around it, so the layer is built around those:

- **A pluggable backend.** `register_backend(name, fn)` — an engine is a function taking a PIL image
  and returning `(text, confidence)`. Tesseract is registered automatically when its binary is on
  PATH; RapidOCR registers itself if the pip package is installed. Neither is required.
- **Per-engine preprocessing.** This is the finding of the session. Tesseract is a classic binarising
  OCR and wants a clean, deskewed, ~300 DPI black-on-white page. RapidOCR is a learned detector
  trained on colour photographs: binarising throws away the gradients it depends on, and pre-upscaling
  is worse than useless because it resizes internally to a fixed max side anyway. One universal
  pipeline was the bug; there are now per-engine profiles.
- **A pixel ceiling.** RapidOCR internally resizes to `(736, 4992)` and the float64 copy is 84 MB.
  Handing it a big image produced `std::bad_alloc` from *inside a dependency*, which is not a failure
  this module should let through — so images are fitted to 4 MP before any engine sees them.
- **Cleaning that does not guess.** Hyphenated line breaks are rejoined, curly quotes and dashes
  normalised, ragged spacing collapsed, lines of pure noise dropped. No dictionary correction and no
  `rn`→`m` substitution: those change meaning, and `teh` stays `teh` on purpose.
- **Honest absence.** No engine means `ok=False` with the install command, never an empty string that
  looks like "no text in this picture". An empty result and a missing engine are different answers.

**Documents: a PDF text layer is never OCR'd.** A text layer is what the document actually says; OCR
is a lossy guess about pixels. `documents.read()` routes by kind and reports which route each page
took — `text-layer`, `ocr` or `empty` — and the document's confidence is the **weakest** OCR page,
because an average hides the one page that was guessed.

## What could not be verified here, and why

**No OCR engine could be run in this pod.** Tesseract needs root (`apt`) and there is none. RapidOCR
installs with pip and imported fine — it produced one successful read at **0.992 confidence** before
the pod recycled — but on the current pod every read fails with `std::bad_alloc` from inside
onnxruntime, at 308 MB RSS with 2 GB reported free. That is an environment limit, not a code defect.

**This means one earlier claim in this session was wrong.** I wrote that preprocessing scored 0.993
without and 0.000 with, and concluded preprocessing hurts. That measurement was contaminated: the
0.000 runs were memory failures, not preprocessing failures. The per-engine profiles are still the
right design — tesseract genuinely wants binarised input and a colour-trained detector genuinely does
not — but the number I first quoted did not prove it. The honest statement is: **the design is
reasoned from how each engine works, and the real read is verified in CI.**

## How it is tested

27 suites, 307 checks. `tests/test_ocr.py` has 26 checks and is written so it passes on a machine
with no OCR installed:

- a **stub engine** drives the whole path deterministically (cleaning, notes, confidence, errors);
- **no engine** is asserted to be an answer, not an empty string;
- an engine that **raises** is reported, not propagated;
- preprocessing is tested on its own terms — Otsu is asserted to *separate the two populations*
  rather than to land in a range (with balanced spikes every threshold between them scores
  identically, so a range would be asserting something Otsu does not promise);
- deskew is tested by rotating a rendered page and recovering the angle;
- the PDF text layer is asserted to never be OCR'd, and a page with no layer is asserted not to be
  reported as text;
- one conditional test does a **real read** when a real engine exists, and says so plainly when it
  does not.

`tests.yml` now installs `tesseract-ocr` on the runner, so the real read is proven end to end on
every push — on the machine where it can actually run.


---

# Closing the red, and closing the hole that let it through

All six workflows are green on `771a877d`. The two red runs in the list are on `4caf7df5`, the commit
before the pymupdf fix — history, not a live failure. But "the Actions page looks red" was never the
real problem, so this pass fixed the two things underneath it.

**1. A skip was masquerading as a pass.** `test_a_real_engine_reads_rendered_text` returns quietly
when no OCR engine is installed — correct on a laptop, and on a runner it is a green that proves
nothing. CI now sets `IRA_REQUIRE_OCR=1`, and with that set a missing engine is a **failure**:

```
IRA_REQUIRE_OCR=1 python3 tests/test_ocr.py
  FAIL  test_a_real_engine_reads_rendered_text: IRA_REQUIRE_OCR=1 but no OCR engine is
        installed — this run would have passed without testing anything
```

**Verified from the run logs, not from the badge.** The `tests` job on `771a877d` shows
`tesseract-ocr` unpacking (libtesseract5 5.3.4) and `test_ocr OK 26/26 passed` with **no skip line**,
which means the real read took the assertion path and recovered the text. That is the end-to-end
proof that the previous turn could not make from this pod.

**2. `tools/preflight.py` — ask the question CI will ask.** Five gates in the same order CI runs them
(dependencies declared → strict lint → advisory lint → every suite → deep check), stopping at the
first failure and printing the command to reproduce it. Three times in one session a push went red
for something the local suite could not see; running the same gates in the same order is the only
fix that generalises.

```
preflight: 5 gates, the same ones CI runs
  dependencies declared  PASS   38 modules and 27 test files import
  lint (strict)          PASS
  lint (advisory)        PASS
  every suite            PASS   27 suites
  deep check             PASS   all seven checks
all gates passed: CI should be green
```


---

# OCR over the scans — and why it is the wrong tool for most of them

## The real cause of every OCR failure in this pod

Twice I blamed memory. Both times it was wrong. The actual limit:

```
RLIMIT_AS (soft)  = 1,572,864,000 bytes   ← 1.5 GB of VIRTUAL address space, per process
free              = 2,097,000 KB          ← 2 GB, which is why this looked impossible
RLIMIT_AS (hard)  = unlimited             ← so the soft limit can simply be raised
```

An OCR engine maps its models and then a page render on top, crosses 1.5 GB of *address space*, and
`malloc` fails — while `free` reports two gigabytes available. Two earlier fixes were symptoms:
`OMP_NUM_THREADS=1` avoided one arena allocation, and freeing pages aggressively avoided another.
The cause was the limit. `tools/ocr_scans.py` raises it to the hard limit on start-up and says so.

That is worth recording as a general lesson: **`free` is not the memory limit.** On a container,
`RLIMIT_AS` and the cgroup bound are the limit, and a `std::bad_alloc` at 308 MB RSS with 2 GB "free"
is the signature of an address-space cap, not of a shortage.

## What the OCR actually recovered

15 files, 59 pages, 5,955 characters — at confidence 0.95–0.99, so the engine was reading them
correctly.

```
101 characters per page
```

A text page carries 1,500–2,500. These are **not photographed text** — they are diagram pages:
histology slides, embryology figures, spotting specimens, with a handful of labels each. OCR
faithfully recovered the labels and nothing else, because there is nothing else to recover.

**So OCR was the right tool for the wrong problem.** The remaining notes are not unread text; they
are pictures of specimens. Reading them needs *vision* — looking at the page and describing what is
in it — not character recognition. That is a different capability, and it costs a look per page
rather than a millisecond per document.

## Two more honest notes

**Drive download links are presigned and expire after about an hour.** A resumed run the next day
fails on every file with what looks like a broken download. The tool now says "stale download link —
refresh the manifest", because "download failed" sent me looking at the wrong thing once already.

**The batch is resumable and budgeted.** `tools/ocr_scans.py --run --budget 240` OCRs what fits in
the time box, records each file in `data/drive/ocr_state.json`, and picks up where it stopped. A
full pass over the remaining 66 files needs fresh links and roughly another hour of engine time.


---

# The last book: Guyton, and what adding it actually did

## What was missing

`Guyton and Hall Textbook of Medical Physiology, 14ed` — 62 MB, 1,028 pages — had failed every earlier
attempt with "download failed", which turned out to be an expired presigned link. Fetched fresh and
extracted: **1,840,087 characters of physiology** from the text layer, no OCR needed.

The corpus goes from 6,054,799 to **7,900,929 characters** (45 documents, ~1,975,232 tokens).

## Retrained, same config, same seed

```
BEFORE (without Guyton)   held 1.8893   bigram 2.5349   vs_bigram +0.6456
AFTER  (with Guyton)      held 1.9502   bigram 2.5714   vs_bigram +0.6212
```

**Both numbers moved the "wrong" way, and both are correct.** The absolute loss rose because Guyton is
harder, more diverse text than a histology atlas; the bar rose with it, from 2.5349 to 2.5714; and the
margin shrank slightly. A bigger, harder corpus at the same 61,536 parameters buys less, not more.

## Why — and the policy already knew

```
61,536 params · 1,975,232 tokens · 32.1 tokens per parameter
growth policy: HOLD — "inside the healthy band; a bigger model would be undertrained by construction"
```

The model is not data-starved. At 32 tokens per parameter it is roughly in proportion with what it is
being asked to learn, which is exactly why adding a book did not improve it: **the limit here is
capacity, not corpus.** Getting better on this material needs more parameters *and* more data
together — a bigger model on this corpus would be undertrained, and this model on more corpus is
already at its ceiling.

That is the same conclusion the retrieval result pointed at from the other side, and it is worth
stating plainly rather than dressing up: at 61k parameters she memorises orthography, not medicine.

## What did improve

The library now answers physiology from Guyton rather than from a histology atlas:

```
"what regulates glomerular filtration rate"
  -> "It also regulates the glomerular blood flow and glomerular filtration rate." [051.txt]

"oxygen dissociation curve"
  -> "Increase in Pco2, decrease the O2 affinity to haemoglobin and shifts the oxygen
      haemoglobin dissociation curve to right..." [051.txt]
```

20 books, 1,158 passages. That is the part of this that is genuinely useful today.
