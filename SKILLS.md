# Skills — the 30 that must survive, and where each one stands

The old repo carries 30 skills. A rebuild is not done until each one either exists here with
its own self-test, or is retired by Aryan with a reason. This page is the scoreboard, and it is
updated by hand because a number that updates itself is a number nobody checks.

**Status: 3 of 30 rebuilt, 38 self-test checks between them.**

The three that are done were chosen because they are deterministic: money maths, an emotion
model, and a gridworld can all be tested without a language model, so "it works" means something
today rather than after the model is conversational. The 27 that remain are mostly ones whose
value is in *reasoning over text* — which needs the model first.

| # | old skill | status in this repo |
|---|---|---|
| 1 | `ira-affective-forecasting` | not started |
| 2 | `ira-ambient-intelligence` | not started |
| 3 | `ira-cognition` | not started |
| 4 | `ira-consult-bridge` | not started |
| 5 | `ira-creative-forge` | not started |
| 6 | `ira-curiosity-engine` | not started |
| 7 | `ira-data-science` | not started |
| 8 | `ira-directed-forgetting` | not started |
| 9 | `ira-dual-process-recognition` | not started |
| 10 | `ira-emotional-intelligence` | **rebuilt** → `affect` — PAD read, Plutchik octants, position-aware negation (EN + Hinglish), intensity multipliers, three empathy levels — **partial**: the regulation strategies and the learning-from-outcome loop are not rebuilt |
| 11 | `ira-finance` | **rebuilt** → `finance` — new-regime tax FY 2025-26 (slabs verified against PIB + incometaxindia), SIP, lumpsum, EMI, emergency fund — **partial**: old-regime slabs, HRA and the retirement corpus are not rebuilt |
| 12 | `ira-hindsight-guard` | not started |
| 13 | `ira-inhibitory-control` | not started |
| 14 | `ira-intertemporal-choice` | not started |
| 15 | `ira-learning-system` | not started |
| 16 | `ira-metacognition` | not started |
| 17 | `ira-outside-view` | not started |
| 18 | `ira-prospective-memory` | not started |
| 19 | `ira-question-expander` | not started |
| 20 | `ira-remembered-utility` | not started |
| 21 | `ira-retrieval-inhibition` | not started |
| 22 | `ira-set-shifting` | not started |
| 23 | `ira-sim-lab` | **rebuilt** → `simlab` — gridworld, BFS, value iteration, Q-learning, three solvers that check each other — **partial**: the policy sweep and replay view are not rebuilt |
| 24 | `ira-software-engineer` | not started |
| 25 | `ira-spreading-activation` | not started |
| 26 | `ira-theory-forge` | not started |
| 27 | `ira-training-core` | not started |
| 28 | `ira-trust-calibration` | not started |
| 29 | `ira-updating` | not started |
| 30 | `ira-world-memory` | not started |

## The rule for a rebuilt skill

`ira_ai/skills/base.py` refuses to register a skill that declares no postcondition, or whose own
self-test fails. That refusal is the whole point: the old project accumulated 30 skills and could
not say which of them worked. A skill here proves itself at import time or it does not exist.

## What a skill may not do

- Return a number it did not compute. Every figure in `finance` is arithmetic over a sourced
  slab table, and the table carries its source and the date it was checked.
- Claim a check it did not run. `prove()` runs the selftest and returns the count.
- Hide a limitation. The tax skill says in its own output that marginal relief and deductions
  are not modelled, rather than producing a confident wrong number.
