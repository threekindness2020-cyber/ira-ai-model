# HYPOTHESES — falsifiable claims, with their confidence

Every entry: a one-sentence claim, a calibrated confidence, the predictions it makes, the
falsifiers stated BEFORE the test, and at least one rival that fits the same evidence.

---

## H-2026-11-01-A — a composer beats a small model for a system whose model cannot converse

**Claim.** For a system whose only language model is a 106k-parameter character model at
+0.62 nats over a bigram, a deterministic composer produces more useful answers than wiring that
model into the prose — because the skills already compute the hard part and the model would only
add noise. **Confidence 0.85.**

**Predictions.** (1) Composed answers carry correct numbers that a person can check by hand.
(2) The composer's output is testable like any function, so regressions are caught by the suite
rather than by reading. (3) A generated answer from the current checkpoint would be judged worse
by a person, and would not be checkable at all.

**Falsifiers.** If the checkpoint could answer a held-out question with a correct, checkable
figure, this claim loses. If composed answers turn out to be too rigid for real questions, the
composer is the wrong shape.

**Result.** Prediction (1) held: the ₹97,500 figure in the daily report recomputes by hand from
the published slabs. (2) held: 8 speak checks, and a failing postcondition degrades to the
fallback instead of shipping an unchecked string. (3) not tested — judging generated prose
needs a reader, and the claim does not depend on it.

**Rival that fits the same evidence.** *"The composer only looks good because the questions were
picked to suit it."* Fair. The mitigation is structural rather than rhetorical: when nothing
matches, the system says so, and that path is tested. A composer that answered everything would
be the failure mode, not the success.

**What would change my mind.** Five real questions from Aryan that the router sends to the
fallback, or two composed answers whose numbers are wrong.

---

## Notes

- Confidence is a probability, not a vibe, and it moves with evidence.
- A hypothesis that keeps needing excuses gets dropped.
