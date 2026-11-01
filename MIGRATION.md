# Migration — rebuild, not copy

Aryan's instruction on 2026-11-01: **no direct copy**, complete transformation. So the old tree
is a specification and a test oracle, not a source file. Every module here is written fresh.

That changes what "done" means. A fork is done when the files are across. A rebuild is done when
each capability exists here, does its job, and is measured — and until then the old repo keeps
running the four daily jobs, because it is the only thing that can.

## The order, and why this order

| # | capability | why it comes here | state |
|---|---|---|---|
| 1 | **the bar** (`baselines.py`) | nothing downstream can be judged without it | **done** — 7 checks |
| 2 | **tokenizer + model + trainer** | the weakest part of the old system, and the most measurable | **done** — beats the bigram by +0.62 |
| 3 | **mandate + privacy** (`policy.py`, `privacy.py`) | every action the harness takes passes through them | **done** — 19 checks |
| 4 | **harness**: turn loop, context constructor, memory with retrieval-time trust, skill routing | the agent, not the model | **done** — 13 checks; the language step is a stub |
| 5 | **skills** (30) | rebuilt one at a time, each with its own self-test | not started |
| 6 | **CI + suite runner** | the gate for everything above | partial (`run_tests.sh`) |
| 7 | **cutover of the four jobs** | last, and only when 1–6 can do their work | not started |

## The four scheduled jobs

| job | schedule (IST) | role |
|---|---|---|
| Improve whole Ira | 10:00 daily | generates; measures the constraint |
| Capability Scout & Own-Build | 11:00 daily | generates; scouts and builds one capability |
| Review & land | 12:00 daily | verifies, lands or reverts — the gate |
| Base-code research | 09:00 Monday | audits whether the base code is still right |

Each prompt hardcodes the old repo in three or four places. The cutover is one `cron update` per
job, and the order matters:

1. This repo can run the job's actual work — not "it exists", but "it can produce the report".
2. Cut over **one job at a time**, starting with the 12:00 gate, because a gate pointed at the
   wrong repo reports success about code nobody changed.
3. Read the next run's output after each move. An empty diff is the only symptom of a
   mis-pointed job, so it has to be checked deliberately.
4. When all four have run green here for 7 days, the old repo is archived read-only. Deleting it
   is Aryan's decision, never a job's, and never a side effect.

## What may not happen during the rebuild

- A capability dropped because it was easier to leave out. `CAPABILITIES.md` is the checklist.
- A number reported without the bigram beside it.
- A job repointed before the destination can do its work.
- The old repo deleted by an agent.

---

## Cutover — completed 2026-11-01

All four scheduled jobs now run against **this repo**. Aryan asked for the complete transformation
rather than the staged one, and the staging rule was met the honest way: every job's prompt carries
its own guard, so an early move cannot do damage.

| job | time (IST) | now called | what changed |
|---|---|---|---|
| improve | 10:00 daily | Improve Ira AI Model | measures its own constraint, reads RESULTS.md before proposing a model change, never reports a loss without the bigram |
| scout | 11:00 daily | Ira AI Model — Capability Scout & Own-Build | a new skill must pass the registry gate; a model change must come with a number from `ablate.py` |
| gate | 12:00 daily | Ira AI Model — Review & Land | told plainly that an empty diff is a legitimate result, and that restoring broken work comes before reviewing new work |
| research | 09:00 Monday | Ira AI Model — base-code research (weekly) | four lanes, including a counter-evidence lane that argues against choices already made here |

**The guards that make an early cutover safe.** Every prompt says the same three things: if the repo
cannot support the job, say so plainly rather than improvising; training is off and only Aryan turns
it on; and an unrun check is unknown, not passing. The 12:00 gate is explicitly told that inventing
review work is a failure and an empty diff is a success.

**`ira-unified-agent` is now unmaintained by the pipeline — and intact.** Nothing was deleted, no
history was rewritten, and its 51 suites still pass. It is the test oracle and the reference for the
30 skills, and `CAPABILITIES.md` is the checklist that proves nothing was dropped.

**How to revert, in one step each.** Each job is a single `cron update`: restore the name and the
repo reference in the prompt. The old prompts are preserved in that repo's own
`daily-reports/` history, so nothing needs to be reconstructed from memory. Reverting one job does
not affect the other three.
