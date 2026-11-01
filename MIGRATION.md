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
