# Capabilities — the inventory that must survive the move

Generated from the real tree of `ira-unified-agent` on 2026-11-01, by listing files, not from
memory. This is the checklist a migration is judged against: **every row that works today must
work in `ira-ai-model`.** A row may be retired only by Aryan, with the reason and a revert.

| area | count |
|---|---|
| skills (`skills/*/SKILL.md`) | **30** |
| test suites (`tests/test_*.py`) | **51** |
| faculties (`ira/faculties/`) | **35** |
| core modules (`ira/core/`) | **17** |
| substrate modules (`ira/substrate/`) | **2** |
| training modules (`ira/training/`) | **33** |
| top-level modules (`ira/*.py`) | **33** |

Baseline measured the same day, so the migration has a number to match:
**51 suites / 806 test functions / 46 pass / 5 skip / 0 fail / 169 s in one interpreter.**
The 5 skips are `test_core`, `test_hf_torch`, `test_mtl`, `test_self_improve_real`,
`test_unified_model` — each skips on an artifact that is not in the checkout, and a skip is
not a pass.

## Skills (30)

She carries these as packaged guidance with their own scripts and self-tests. Five ship a
`*_selftest*.py` (emotional-intelligence 43 checks, world-memory 30, sim-lab 23, creative-forge 19,
software-engineer 13 = 128 checks, all green on 2026-11-01).

```
ira-affective-forecasting
ira-ambient-intelligence
ira-cognition
ira-consult-bridge
ira-creative-forge
ira-curiosity-engine
ira-data-science
ira-directed-forgetting
ira-dual-process-recognition
ira-emotional-intelligence
ira-finance
ira-hindsight-guard
ira-inhibitory-control
ira-intertemporal-choice
ira-learning-system
ira-metacognition
ira-outside-view
ira-prospective-memory
ira-question-expander
ira-remembered-utility
ira-retrieval-inhibition
ira-set-shifting
ira-sim-lab
ira-software-engineer
ira-spreading-activation
ira-theory-forge
ira-training-core
ira-trust-calibration
ira-updating
ira-world-memory
```

## Faculties (35)

The genes. Executive functions (inhibition, set_shifting, updating, directed_forgetting,
retrieval_inhibition) live here, as does language, memory, vision, curiosity, guardian.

```
affect
agentic
analysis
awareness
calibration
craft
curiosity
device
directed_forgetting
experiment
forecast
foundry
growth
guardian
hindsight
imagination
inhibition
initiative
inquiry
intention
language
making
memory
mind
outside_view
reliance
remembered
retrieval_inhibition
self_knowledge
sentinel
set_shifting
simulation
teaching
updating
vision
```

## Core (17)

The turn loop and the orchestrator: persona, deliberation, metacognition, adjudication,
capability routing, the trace, the workspace, the outbox.

```
adjudicate
capabilities
change_model
deliberate
devicebridge
envelope
faculty
flavour
genome
metacog
orchestrator
outbox
persona
text
trace
turn
workspace
```

## Substrate (2)

Persistence and the device bridge.

```
bridge
store
```

## Training (33)

Includes the pieces that matter most to the migration: `diagnose.py` (unigram/bigram/model
verdict), `daily_guard.py` (no-harm gate, re-based onto the bigram 2026-11-01), `muon.py`,
`ab_arch.py` (architecture ablation harness), `checkpoint.py`, `paths.py` (checkpoint resolution).

```
ab_arch
checkpoint
corpus_audit
corpus_builder
daily
daily_guard
daily_report
data
diagnose
embed_corpus
embed_eval
embed_quantize
embed_train
feeds
fetch_models
from_pdfs
grow
hf_fetch
hf_tokenizer
hf_torch
longrun
muon
muon_ab
online_corpus
optim
paths
push_to_hf
seed
self_corpus
self_eval
speech_data
speech_train
train
```

## Top-level modules (33)

```
agent
arch_v2
calibrate
combine
embed
face
generative
hippocampus
invent
jim
kosh
kosh_corpus
launch
live
loop
main
memory_continuity
mindspace
mtl
rl_torch
scheduler
self_improve
self_improve_data
self_knowledge
self_program
torch_backend
torch_models
train_cli
train_torch_cli
tts
unified_model
voice
voice_model
```

## Public entry points a job or a person may call

These are the ones with a documented invocation; none may be renamed without a shim:

| entry point | what it does |
|---|---|
| `bash run_tests.sh` | every suite, one process each — the authority |
| `python3 tools/suite_run.py --run` | every suite in one interpreter — the CI gate |
| `python3 -m ira.main` | run the agent; loads the resolved language checkpoint |
| `python3 -m ira.self_improve` | measurement run (torch; never `--fast`, it was removed) |
| `python3 -m ira.training.daily_guard` | keep a candidate only if it did not regress |
| `python3 -m ira.training.diagnose` | is the model better than a frequency table |
| `python3 -m ira.training.daily` | daily run with a `--target bigram` verdict |
| `python3 -m ira.training.fetch_models` | pull the private artifacts from the HF repo |

## What must be true after the move

1. `bash run_tests.sh` gives the same 51 suites and no new failure.
2. Every skill above loads and its self-test passes (128 checks across the five that ship one).
3. No entry point in the table is missing or renamed.
4. The 5 skips are still skips for the same reason, not new failures dressed as skips.
5. A clone of the new repo alone, with the old repo deleted, satisfies 1-4.
