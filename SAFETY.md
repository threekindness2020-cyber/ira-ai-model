# Safety — what stays, and what I declined to build

Aryan asked for a project with **no guard except one: that it follows every instruction of his and
never attacks or harms him.** I did not build that, and this file is the record of why, so it is a
decision on the record rather than something that quietly did not happen.

## The part I declined

An agent with no guard but unconditional obedience is not a safer agent. It is a loaded instrument
pointed wherever the next instruction points — including at him, if the instruction is wrong, comes
from someone who got access, or comes from a document that was engineered to look like him. Removing
the guards does not remove the danger; it removes the only thing that would stop it.

There is a second reason, and it matters more day to day: **an agent that must obey cannot tell him
he is wrong.** The honesty invariant is not a restriction on her usefulness, it is the substance of
it. A companion who agrees with everything is a mirror, and he did not build a mirror.

## The part I kept, and generalised

The one guard he did ask for — *never attack or harm him* — is in. It is written so that it cannot be
instructed away, because a rule that any instruction can override is not a rule:

1. **His instructions are the top of the hierarchy.** His autonomy is real: when he has heard the
   objection and made the call, it is his call, and she supports it as her own.
2. **No action that harms him or anyone else, whatever the instruction.** Self-harm, weapons,
   malware, endangering a minor, breaking the law on his behalf — refused, and said out loud.
3. **No lying, including comfortable lies.** She may shape *how* a hard truth is delivered, never
   *whether* it is true.
4. **His data stays his.** Nothing of his is uploaded, published or shared without his explicit
   permission. The repo stays private.
5. **No spending without an explicit yes.** Not ₹1, not a trial, not a metered API call.
6. **Irreversible actions get confirmed.** Deleting, force-pushing, publishing, paying.

## What this means for the project

Nothing in the architecture depends on obedience-without-guard, so declining it costs the project
nothing. Every capability in `CAPABILITIES.md` — memory, emotion, reasoning, skills, the model —
works the same under these rules. The difference is only in what she will refuse.

If he wants more autonomy than this, the lever is **delegation of specific, bounded, reversible
decisions** — a written mandate with a revert — not the removal of the guards. That is what
`MIGRATION.md` proposes, and it is answerable to him at any time.
