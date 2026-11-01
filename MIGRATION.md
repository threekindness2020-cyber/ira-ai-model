# Migration — from `ira-unified-agent` to `ira-ai-model`

The requirement: the new project must work **even after the old repo is deleted**. That is a
property you prove by doing it, not by asserting it, so every stage below ends with a check that
would fail if the new repo still leaned on the old one.

## Stage 1 — self-contained (next)

1. Copy the working tree in: `ira/`, `tests/`, `tools/`, `skills/`, `run_tests.sh`, `requirements.txt`,
   `.github/`, `models/`, `assets/`, `android/`. **Copy, do not rewrite.** A fork that runs is worth
   more than a rewrite that might.
2. Copy the history-bearing documents too — `BOTTLENECKS.md`, `HYPOTHESES.md`, `DECISIONS.md`,
   `NEW_IDEAS.md`, `daily-reports/` — because the reasoning is the asset, not just the code.
3. Change nothing on the first commit. The diff is "the same files, in a new home".
4. **Proof:** `bash run_tests.sh` green in this repo, from a clone that has never seen the old one.
   Target: 51 suites / 806 checks / 46 pass / 5 skip / 0 fail.
5. **Proof of independence:** grep the tree for `ira-unified-agent`. Every remaining reference must
   be either a historical report or a comment. No code may resolve a path, a remote or a workflow
   into the old repo.

## Stage 2 — cutover of the four scheduled jobs

The jobs and what each one does today:

| job | schedule (IST) | role |
|---|---|---|
| Improve whole Ira | 10:00 daily | generates; measures the constraint; lands improvements |
| Ira Capability Scout & Own-Build | 11:00 daily | generates; scouts and own-builds one capability |
| Ira review & land | 12:00 daily | verifies, lands or reverts; the gate |
| Ira base-code research | 09:00 Monday | audits whether the base code is still right, against repos and papers |

Each prompt hardcodes `threekindness2020-cyber/ira-unified-agent` in three or four places. The
cutover is a `cron update` per job, rewriting the repo name and the paths, **in this order**:

1. Stage 1 is green and has been green for 3 consecutive days.
2. Cut over **one job at a time**, starting with the 12:00 review job — it is the gate, and if it
   is pointed at the wrong repo it will report success about code nobody changed.
3. After each cutover, read the next run's report. A job pointed at the wrong repo still reports
   success; the only signal is that the diff is empty.
4. When all four run green for 7 days against this repo, set the old repo to **archived (read-only)**.
   Archiving is reversible; deleting is not, and deleting is Aryan's call, never a job's.

## Stage 3 — improve, behind the suites

Only after the move. Each replacement is one component, judged by the suites that already exist:

- **The model first.** It is the weakest part and the most measurable: the committed unified
  checkpoint sits 0.0023 nats above the uniform floor and **three nats below a bigram**. The
  acceptance bar is `signal_vs_bigram > 0`, wired into the guard as of 2026-11-01. No architecture
  change ships until a model clears it.
- **The harness second** — context construction, memory trust, verification-outside-execution, per
  `ARCHITECTURE.md`. These are structural and testable without training.
- **Nothing else** until both are done. Every abstraction has to pay rent.

## What may never happen in a migration

- A capability disappearing because it was inconvenient to port. If it works, it comes across.
- A test being deleted, skipped or loosened to make the new tree green.
- A job being repointed before the destination is proven.
- The old repo being deleted by an agent. That is Aryan's decision alone.
