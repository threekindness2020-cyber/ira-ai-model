# BOTTLENECKS — the one measured constraint per day, newest on top

A system built for the old pace becomes the bottleneck the moment one stage speeds up. Fixing
the fastest-moving part is wasted work; fixing the slowest is the entire gain. Named again every
day, with numbers.

---

## 2026-11-01 — the language step: 30 tested kernels with no way out to a person

**The constraint.** `speak` was a stub. The model beat a bigram (+0.6192 nats), all 30 skills
were rebuilt with 125 self-test checks, the harness routed and selected context correctly — and
none of it could answer a question, because there was no path from a computed result to a
sentence.

**The numbers.** 8 suites / 62 checks green in 10 s; 125 in-skill checks; 30 of 30 skills
mapped. Before the fix, four real questions produced four identical fallback strings.

**What was done.** `ira_ai/speak.py`: a composer that emits the answer, the numbers behind it,
and the skill's own stated limit, in that order — and says plainly when nothing matched.
Deliberately NOT a generated sentence: the only checkpoint here is a 106k character model that
beats a bigram on one book, and using it for prose would replace tested numbers with plausible
noise.

**Next bottleneck.** Nothing consumes this yet — the four scheduled jobs still point at the old
repo, so the new one improves only when a person opens it.
