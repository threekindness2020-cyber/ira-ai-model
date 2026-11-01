# Skills — all 30, and what each one became

**Status: 30 of 30 rebuilt**, as 8 modules carrying 125 self-test checks. Every old name maps to
a kernel below; nothing was dropped and nothing was renamed away.

The rebuild is not a port. Where the old skill used a superseded method, the kernel uses the
current one and says so:

| old | new | why |
|---|---|---|
| SM-2 spaced repetition (SuperMemo, 1987) | **FSRS** — the Difficulty/Stability/Retrievability model Anki ships as of 23.10 | SM-2 has one "ease" number and cannot handle a late review; FSRS predicts retrievability from the actual elapsed time, and needs fewer reviews for the same retention. Verified against the Anki manual and the open-spaced-repetition algorithm wiki. |
| a single exponential forgetting curve | FSRS's `R(t,S) = (1 + F·t/S)^DECAY` | the exponential is the classic mistake; the FSRS curve is fitted to real review histories and is exact at `R(S,S) = 0.9` |
| trust as a running average | **Beta reliability with a Jeffreys prior** | a source with a perfect record still reads 0.99, not 1.0 — it can surprise you |
| negation as a word list | **negation by position** | English puts the negator before ("not happy"), Hinglish after ("khush nahi hoon"); a single left-to-right pass gets the second wrong |
| skills as prose that claims to work | **a registry that refuses** | no postcondition, or a failing selftest, means no registration |

## The mapping

| # | old skill | kernel in this repo | what it does |
|---|---|---|---|
| 1 | `ira-affective-forecasting` | `memory_skills.forecast` | impact bias: prediction pulled toward observed as time passes |
| 2 | `ira-ambient-intelligence` | `memory_skills.diff` | added/removed/changed; unchanged is not news |
| 3 | `ira-cognition` | `reasoning.deduct / bayes` | modus ponens over rules; Bayesian update |
| 4 | `ira-consult-bridge` | `judgment.frame_decision` | do-nothing branch, reversibility flag, 10/10/10 horizons |
| 5 | `ira-creative-forge` | `work.diverge + diversity` | SCAMPER, plus a guard that calls COLLAPSED when ideas converge |
| 6 | `ira-curiosity-engine` | `reasoning.information_gain` | KL divergence from prior to posterior, in nats |
| 7 | `ira-data-science` | `work.profile / correlate` | quantiles, IQR outliers, and a median-first rule when skewed |
| 8 | `ira-directed-forgetting` | `executive.directed_forgetting` | list cue costs more than an item cue, and loses the context |
| 9 | `ira-dual-process-recognition` | `judgment.signal_detection` | d' and criterion: signal strength vs willingness to say yes |
| 10 | `ira-emotional-intelligence` | `affect` | PAD, Plutchik octants, position-aware negation, three empathy levels |
| 11 | `ira-finance` | `finance` | FY 2025-26 new-regime tax from a sourced slab table, SIP, EMI |
| 12 | `ira-hindsight-guard` | `judgment.hindsight` | process vs outcome: a good decision badly rewarded is 'unlucky' |
| 13 | `ira-inhibitory-control` | `executive.stop_signal` | Logan's race — stopping depends on the delay, not on willpower |
| 14 | `ira-intertemporal-choice` | `judgment.hyperbolic / quasi_hyperbolic` | hyperbolic and beta-delta; the shape that allows reversals |
| 15 | `ira-learning-system` | `memory_skills FSRS` | **FSRS, not SM-2** — DSR model, exact retrievability and interval |
| 16 | `ira-metacognition` | `reasoning.calibrate` | Brier score plus the over-confidence gap |
| 17 | `ira-outside-view` | `reasoning.reference_class` | inside-view estimate pulled toward the base rate |
| 18 | `ira-prospective-memory` | `memory_skills.prospective` | cue-triggered intentions, with a monitoring cost per held item |
| 19 | `ira-question-expander` | `reasoning.doors` | six door types, always all six — the expander does not choose |
| 20 | `ira-remembered-utility` | `judgment.remembered_utility` | recency-weighted utility with the discount reported |
| 21 | `ira-retrieval-inhibition` | `executive.retrieval_induced_forgetting` | practice strengthens one item and suppresses its rivals |
| 22 | `ira-set-shifting` | `executive.switch_cost` | switch cost as a percentage over the repeat baseline |
| 23 | `ira-sim-lab` | `simlab` | gridworld, BFS, value iteration, Q-learning — three solvers that check each other |
| 24 | `ira-software-engineer` | `work.review_code` | hard/soft split: a hardcoded key is not a long function |
| 25 | `ira-spreading-activation` | `memory_skills.spread` | weighted graph spread with decay by distance |
| 26 | `ira-theory-forge` | `reasoning.critic` | a claim with no falsifier or no rival fails the gate |
| 27 | `ira-training-core` | `work.profile_corpus` | entropy, duplication ratio, repeat runs — size is the least useful number |
| 28 | `ira-trust-calibration` | `judgment.trust_update / staleness_penalty` | Beta reliability with a Jeffreys prior, decaying with time |
| 29 | `ira-updating` | `executive.update` | capacity with displacement, not decay |
| 30 | `ira-world-memory` | `memory_skills.WorldMemory` | people, projects, preferences — durable structure, not a chat log |

## The rule

`ira_ai/skills/base.py` refuses to register a skill with no postcondition or a failing self-test.
That refusal is the whole design: the old repo carried 30 skills and could not say which worked.

## What these are, honestly

These are **kernels**, not full agents. Each computes a real quantity or enforces a real
structural check, and each proves itself — but none of them reasons over free text yet, because
`speak` is still a stub. What they give today is a floor: the arithmetic of memory, judgement and
reasoning is correct and tested, so when the language step arrives it composes with something
that already works instead of inventing it again.
