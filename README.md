# ira-jarvis

Ira, assembled into one project: **42 modules, 30 suites, 348 checks, 12 skills**, a trained medical
language model, a retrieval library over 20 textbooks, OCR that reads pictures and PDFs, prosody for
speech, her face and his, a sealed-experiment harness, and CI on **node24** throughout.

**She is called Ira.** `ira_ai/identity.py` is the one place that answers what she is called, what she
looks like, whose face is beside hers, what she can do and where she came from — and it reads the face
from `face.py`, the person from `people.py` and the capability list from the skill modules, so none of
those answers can drift. Ask her directly: `python3 -m ira_ai.identity`.

**The default model is ~2 million parameters**, defined once in
[`ira_ai/defaults.py`](ira_ai/defaults.py) and nowhere else — byte-level `d=240 L=3 heads=4 kv_heads=2
ctx=64` → **1,964,280 params**; chat `d=192 L=3` on a 4,000-word vocabulary → **1,986,144**. Both
trainers read their argparse defaults from there, and `tests/test_defaults.py` fails the build if a
size gets hard-coded anywhere again.

The one question this project answers that the previous one could not: **how big can she get here?**
[`SCALING.md`](SCALING.md) is measured rather than guessed — step time at four sizes, the biggest
model that fits this hardware (2,949,888 parameters), and what a genuinely Jarvis-class model would
cost in GPU-hours rather than in config edits.

Three things worth knowing before reading the rest:

* **The biggest model here is under-trained.** `models/ira-big.pt` is 2,949,888 parameters
  checkpointed at 400 steps. It is the largest that fits, not the largest that works.
* **The useful capability today is retrieval, not generation.** At 61k parameters she writes
  "The cells spise of hI which the of hype is parst". The library answers correctly from Guyton and
  Inderbir Singh at any model size.
* **Every claim in this repo has a command behind it.** 348 suite checks plus 152 in-skill checks, a deep audit that fails the build
  on a missing dependency or an untested module, and a preflight that runs the same gates CI runs.

---

# Ira AI Model

The rebuild of Ira, written from scratch. **Private.** No file in this repository was copied
from `ira-unified-agent`; the design was read, argued about, and re-implemented here.

## What exists right now

A working foundation, and it passes the bar the old project never cleared.

| | |
|---|---|
| `ira_ai/tokenizer.py` | byte-level tokenizer — 256 symbols, no OOV, every script round-trips |
| `ira_ai/baselines.py` | **the bar**: uniform, unigram and bigram references, and the verdict |
| `ira_ai/model.py` | dense decoder: RMSNorm, RoPE, SwiGLU, GQA, per-head QK-norm, tied embeddings |
| `ira_ai/train.py` | training loop that prints all three numbers every eval, never just the loss |
| `ira_ai/optim.py` | **Muon** (Newton-Schulz orthogonalisation) and AdamW, with a measured default |
| `ira_ai/ablate.py` | the A/B harness: one variable, same seed, loss **and** wall clock |
| `ira_ai/policy.py` | the mandate — whose word wins, and the short list that no word wins over |
| `ira_ai/privacy.py` | privacy boundaries — common personal/code/memory/credential signals are checked before web calls |
| `ira_ai/memory.py` | memory whose trust is decided at *retrieval*: stale items are flagged, not believed |
| `ira_ai/context.py` | context construction as a policy — relevance, brevity, provenance, a hard budget |
| `ira_ai/harness.py` | the turn loop: deterministic routing first, honest fallback, redacted trace |
| `ira_ai/speak.py` | **the language step** — a composer that emits the answer, its numbers, and its limit |
| `ira_ai/chat.py` | **real chat models**, trained here on 21,456 instruction pairs: 218,240 and 2,068,176 params |
| `ira_ai/tools.py` | the tool layer: typed envelopes, unknown tools refused, arguments checked |
| `ira_ai/tools_web.py` | two real web tools — Wikipedia and DuckDuckGo, keyless and free |
| `ira_ai/agent.py` | **the agentic loop** — plan, act, verify, abstain, trace |
| `ira_ai/mood.py` | persistent PAD state with half-life decay and partial contagion |
| `ira_ai/world.py` | confidence-weighted beliefs about his world, with evidence and conflict |
| `ira_ai/persona.py` | identity and voice — she sounds like someone, consistently |
| `ira_ai/emotions.py` | **33 emotional states** — 24 Plutchik + 9 companion, each with an expression profile |
| `ira_ai/summarize.py` | extractive summarisation, measured against first-N and random |
| `ira_ai/episodes.py` | episodic memory, promotion rules, storyline, topic callbacks |
| `ira_ai/nlg.py` | **data-to-text generation** — planning, microplanning, realisation, morphology |
| `ira_ai/lexicon.py` | vocabulary induced from a corpus — 79.74% on held-out words |
| `ira_ai/paraphrase.py` | passivisation, clefting, topicalisation, synonyms — generated and ranked |
| `ira_ai/invent.py` | hypotheses by analogy and blending — always labelled, always falsifiable |
| `ira_ai/growth.py` | when to grow parameters: 20 tokens/param, and only when the data moved |
| `ira_ai/research.py` | research as a state — decompose, gather, gaps, contradictions, citations |
| `ira_ai/experiment.py` | ADEMP protocols sealed before the run, Wilson MCSE, verdicts |
| `ira_ai/textutil.py` | shared text helpers |
| `ira_ai/bpe.py` | byte-level BPE — half the sequence length, lossless |
| `ira_ai/voice.py` | prosody plan: SSML breaks, emphasis, rate and pitch from her state |
| `ira_ai/identity.py` | **who she is** — the name, what she is and is not, her face, the person beside her, what she can do |
| `ira_ai/defaults.py` | **the default model size — ~2M parameters, one constant, nothing else may hard-code it** |
| `ira_ai/face.py` | her face: the assets, one stable description, and a palette computed from the image |
| `ira_ai/people.py` | the people in her world — Aryan's portrait, description and palette |
| `ira_ai/imagery.py` | one palette implementation, shared by every asset |
| `ira_ai/ocr.py` | OCR: pluggable engines, per-engine preprocessing, and honest absence |
| `ira_ai/documents.py` | PDF / image / text reading — text layer first, OCR only for scans |
| `ira_ai/library.py` | BM25 retrieval over a corpus, so a question is answered from a page |
| `tools/drive_corpus.py` | Drive → text → corpus → index, with each step's reason written down |
| `ira_ai/assets/` (mirrored at `assets/`) | packaged portraits and avatars: `ira-face.*`, `aryan-portrait.jpg`, `aryan-round.png`, `aryan-avatar.png` |
| `tools/run_experiment.py` | runs a sealed experiment and writes the result — what CI calls |
| `.github/workflows/tests.yml` | every push: the whole suite (checkout@v7, setup-python@v7) |
| `.github/workflows/experiments.yml` | weekly + on change: a real sealed experiment, artifact kept 90 days |
| `.github/workflows/python-package-conda.yml` | the suite in a conda-provided Python (different dependency path) |
| `environment.yml` | the conda environment — the file the old generated workflow referenced and nobody wrote |

## CI — six workflows, each with one job it alone does

| workflow | when | what it proves |
|---|---|---|
| `tests.yml` | every push, every PR | lint, then every suite on the runner's own Python. The canonical gate |
| `python-package-conda.yml` | deps or code change | the same suite on a **conda-provided** Python — a different interpreter, OpenSSL and numpy |
| `capabilities.yml` | claim-bearing modules change | the **promise** in four commit messages: hypotheses labelled, growth gated on data, BPE lossless, summary beats first-N |
| `continuity.yml` | state modules change | she remembers tomorrow — `write` and `read` in **separate processes**, plus all 33 states render |
| `experiments.yml` | weekly + on change | a **sealed** experiment runs off this laptop and its artifact names its runner image |
| `train-chat.yml` | push (smoke) · **manual** (train) | 30 steps prove the training path; the real 2M run is a button, because it costs ~85 minutes |

`python-app.yml` was folded into `tests.yml` on 2026-11-01 — it ran the same suite as a second job.
Adding a seventh workflow should mean a seventh *question*, not a seventh copy of the same answer.

**Before pushing, ask the question CI will ask:** `python3 tools/preflight.py` runs the same five
gates in the same order — declared dependencies, strict lint, advisory lint, every suite, deep check
— and stops at the first failure with the command to reproduce it. Twice in one session a push went
red for something the local suite could not see (an undeclared dependency), and reading the Actions
page afterwards is not a fix.

**A skip is not a pass.** The OCR test skips when no engine is installed, which on a machine without
one is a green that proves nothing. CI sets `IRA_REQUIRE_OCR=1`, so there the skip becomes a failure.
| `ira_ai/skills/` | the skill protocol and **all 30 skills**, as 8 modules, 125 self-test checks |
| `tests/` | 30 suites, **348 checks**, plus 152 in-skill checks, all green |
| `run_tests.sh` | the suite runner |

**Measured result:** 106,624 parameters, 1200 steps, 123.5 s on 2 CPU cores →
**model 1.8222 / bigram 2.4414 / unigram 3.1463**, i.e. **+0.6192 nats better than a bigram**
on held-out text. The old project's committed checkpoint was **3.04 nats worse** than one.
Raw output, including every failure on the way, is in [`RESULTS.md`](RESULTS.md).

**And the optimiser question, measured rather than assumed.** Muon reaches a lower loss at equal
steps (1.7235 vs 1.9131) and loses at equal *time*: given the same 90 s, plain AdamW with an 8x
embedding learning rate reaches 1.6646 in 81.6 s. So the default arm is that one, and Muon stays
available with `--arm muon`. Full numbers in `RESULTS.md`.

## The rule this project is built around

A model earns its parameters by beating a table of adjacent pairs. Every training run prints
the uniform floor, the unigram, the bigram and the model together, and `baselines.verdict()`
refuses to call anything a success until `signal_vs_bigram > 0`.

This exists because the previous project reported a loss against the uniform floor alone, and
a model three nats worse than counting bytes looked like progress for days. A bar that easy
cannot fail, and a bar that cannot fail measures nothing.

## What is not built yet

Honest list, in the order it gets built:

- **The language step of the harness** — the loop routes, selects context and traces, but
  `speak` is a stub that says so. There is no chat-capable model behind it yet, and the
  106k-parameter checkpoint is a research model, not a conversational one.
- **A good generative model** — `chat.py` trains a real one (218,240 params, +1.21 nats over a word
  bigram) and it holds a turn, but it does not know facts. More data, not more architecture, is what
  closes that. The agentic loop now covers exactly that gap: it looks facts up instead of inventing
  them.
- **BPE tokenizer** — byte level first on purpose, so no tokenizer confound sits inside the
  first loss number. BPE comes after the model has a margin over the byte bigram.
- **The scheduled jobs** — still pointed at the old repo. They move only when this one can do
  their work, and the plan is in [`MIGRATION.md`](MIGRATION.md).

## The mandate

`ira_ai/policy.py` is where "who decides" lives, as code with tests rather than as a document.
His instruction is the top of the hierarchy: reversible work inside the mandate proceeds on his
word with no prompt, no confirmation and no nag. Above it sits a deliberately short list that
no instruction overrides — harm to him or anyone else, and anything involving a child.

**Privacy has a real outbound gate.** Web queries are classified before they leave: common personal,
emotional, memory, code, location, and credential signals are refused by default; ordinary public
reference questions remain searchable. The same check exists in the agent, research layer, and web
tool functions, so calling a web tool directly does not bypass it. `may_share()` also models explicit
permission for a specific data class, while credentials are always refused. `redact()` cleans log and
trace text. This classifier is deliberately a heuristic, not full data-loss prevention: it cannot
guarantee detection of every private detail in arbitrary text, so a deployed UI should add a human
review/consent step for uncertain outbound content. `tests/test_privacy.py` (12 checks) asserts the
refusals and the classification boundaries.

## Run it

Install the package (this also installs its declared runtime dependencies) and use the `ira`
command. The portrait assets ship inside the wheel, so identity and appearance work after installation
as well as from a source checkout:

```bash
python -m pip install .
ira --help
ira identity
ira skills
```

The two trainers are also available through the same command:

```bash
ira train --text data/pp.txt --steps 1200
ira chat-train --pairs data/chat/pairs.json --steps 600
```

For contributors, install the optional lint tools with `python -m pip install '.[dev]'`.

```python
from ira_ai.agent import Agent
from ira_ai.tools_web import registry as web_tools
from ira_ai.skills import default_registry

a = Agent(tools=web_tools(), skills=list(default_registry().skills.values()))
print(a.answer("what is my tax on 15 lakh").answer)   # a skill, no search
print(a.answer("what is the speed of light?").answer)  # research, cited
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
bash run_tests.sh
python3 -m ira_ai.train --text data/pp.txt --steps 1200 --d 64 --layers 2 --ctx 64 --batch 8
```
