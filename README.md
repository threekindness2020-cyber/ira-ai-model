# Ira AI Model

The self-contained successor to `ira-unified-agent`. **Private.** Nothing here is published,
and nothing from the old repo is copied anywhere public.

## Status — honest

**Stage 0 of 4. This repo currently contains the plan and the inventory, not the code.**

That is deliberate. `ira-unified-agent` is 606 source files, 51 test suites and 30 skills that
are green *right now* (measured 2026-11-01: 51 suites / 806 checks / 46 pass / 5 skip / 0 fail /
169 s). A blank-slate rewrite that throws that away to chase a better architecture is the
classic way to lose a working system — and it would break the four daily jobs that depend on it
long before the new one is ready.

So the transformation is staged, and each stage is reversible:

| stage | what it produces | done when |
|---|---|---|
| **0 — plan** (this) | architecture spec, capability inventory, migration plan, safety charter | this commit |
| **1 — self-contained** | the working tree copied in, running green from this repo alone | 51/51 suites pass here, with the old repo untouched |
| **2 — cutover** | the four scheduled jobs point here; the old repo goes read-only | jobs run green for 7 days against this repo |
| **3 — improve** | components replaced one at a time behind the existing suites | the model beats a bigram; the harness matches the spec |

"Works even after `ira-unified-agent` is deleted" is a property of **stage 2**, and it is proven
by doing it: clone this repo alone into an empty directory and run the suite. Nothing may reach
outside for a file, a weight, a corpus or a credential it does not carry or fetch itself.

## The four documents

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — the target design, what was chosen, what was **rejected
  and why**, and the one bar every model change must clear.
- [`CAPABILITIES.md`](CAPABILITIES.md) — the inventory that must survive the move. Generated from
  the real tree, not from memory.
- [`MIGRATION.md`](MIGRATION.md) — the staged cutover, including what happens to the four crons.
- [`SAFETY.md`](SAFETY.md) — what the agent will and will not do, and the one request in this
  project I declined.

## The one-sentence version

Keep everything that works, move it somewhere self-contained, then replace it piece by piece
against a measurable bar — starting with the model, which currently loses to a bigram.
