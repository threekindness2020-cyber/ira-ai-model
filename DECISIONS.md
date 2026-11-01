# DECISIONS — what is waiting on Aryan, one line each

| # | the decision | my call | if you say nothing |
|---|---|---|---|
| 1 | Cut the four scheduled jobs over to this repo — one at a time, starting with the 10:00 improve job, or all at once? | **One at a time.** A job aimed at the wrong repo reports success about code nobody changed, and an empty diff is the only symptom. | The 10:00 job moves; the other three stay on the old repo until this one runs green twice. |
| 2 | Train a conversational checkpoint so `speak` can generate instead of compose? | **Not yet.** The current model is 0.62 nats over a bigram on one book; a dialogue corpus and a budget come first. | Nothing trains. Training is off, and only you turn it on. |
| 3 | Retire the 30 old skills' folder structure entirely, or keep them as reference while this repo grows? | **Keep as reference** until this repo has run the four jobs for two weeks. | They stay where they are, untouched. |
