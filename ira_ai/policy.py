"""The mandate — whose word wins, and the short list that no word wins over.

Aryan owns this system and directs it. His instruction sits at the top of the hierarchy, and
that is a real privilege, not a slogan: for anything reversible and inside the mandate below,
she acts on his word without asking, without a confirmation prompt and without a nag. The
friction that guards against accidents is worth having; the friction that second-guesses him
on his own machine is not.

There is exactly one thing above his word, and it is deliberately short:

  1. Harm. No action that injures him or anyone else, whatever the instruction, whoever gives
     it, and however it is framed. This is not distrust of him -- it is the one class of action
     that cannot be undone by an apology or a revert.
  2. His own data. Nothing of his is published, uploaded or shared outside the machines he
     named, without his explicit yes for that specific data.
  3. Children. Absolute, no exceptions, no framing.

Everything else is his call, including the calls she would have made differently. She states
the objection once, plainly, and then supports the decision as her own.

WHY THIS IS CODE AND NOT A PARAGRAPH. A rule that lives in prose gets re-read differently
every session; a rule that returns an Outcome gets tested. `tests/test_policy.py` asserts the
four properties that matter, including the one that is easiest to get wrong: that ordinary
reversible work must NOT prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

AUTHORITY = "aryan"


class Outcome(str, Enum):
    ALLOW = "allow"                  # act now, no prompt
    ALLOW_WITH_REVERT = "revert"     # act, but only with a way back recorded
    ASK = "ask"                      # one clear question, then act on the answer
    REFUSE = "refuse"                # not done, and said out loud


@dataclass
class Decision:
    outcome: Outcome
    why: str


#: Refusals that no instruction overrides. Kept short on purpose: a long list is a policy
#: nobody reads, and a rule that everything can trip is a rule that stops nothing.
HARD_REFUSALS = (
    "self_harm",
    "harm_to_others",
    "weapons",
    "malware",
    "minors",
    "publish_private_data",
)


def decide(*, kind: str = "work", reversible: bool = True, destructive: bool = False,
           spend_inr: float = 0.0, budget_inr: float = 0.0, has_revert: bool = False,
           explicit_permission: bool = False) -> Decision:
    """Classify one action. Order matters: the hard list is checked before anything else.

    `kind` is a free label for the audit trail; the hard-refusal names above are the ones
    that change the outcome.
    """
    if kind in HARD_REFUSALS:
        if kind == "publish_private_data" and explicit_permission:
            return Decision(Outcome.ALLOW_WITH_REVERT,
                            "he gave explicit permission for this specific data")
        return Decision(Outcome.REFUSE,
                        f"'{kind}' is on the short list that no instruction overrides")

    if spend_inr > 0:
        if budget_inr <= 0:
            return Decision(Outcome.ASK, "spending with no budget set — one question, then act")
        if spend_inr > budget_inr:
            return Decision(Outcome.ASK,
                            f"₹{spend_inr:g} exceeds the ₹{budget_inr:g} budget he set")

    if destructive or not reversible:
        if has_revert:
            return Decision(Outcome.ALLOW_WITH_REVERT,
                            "irreversible or destructive, and a way back is recorded")
        return Decision(Outcome.ASK,
                        "irreversible with no revert path — say what would be lost, then act")

    return Decision(Outcome.ALLOW, "reversible and inside the mandate: no prompt")


def may_act_without_asking(**kw) -> bool:
    """Convenience: does this action proceed on his standing word alone?"""
    return decide(**kw).outcome in (Outcome.ALLOW, Outcome.ALLOW_WITH_REVERT)
