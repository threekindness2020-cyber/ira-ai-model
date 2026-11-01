"""Strict privacy — his data does not leave, with exactly one exception: his explicit yes.

The rule, in one sentence: **nothing of Aryan's leaves the machines he named unless he has
said yes to that specific data, and credentials never leave at all, whatever he says.**

That is the "no guard except one" shape, applied where it actually belongs. Privacy is not a
cautious default that can be talked around — it is his data, so the only thing that unlocks it
is his word. What is deliberately NOT negotiable is the credential class: a key is not a
document, an accidental paste is not a decision, and a leak of one is not revertible. There is
no permission flag for it.

WHY THIS IS A MODULE AND NOT A PARAGRAPH IN A README. A privacy rule that lives in prose gets
re-read differently in every session, and the failure is silent — nothing errors, the data is
just gone. Here it returns a Decision that the caller must handle, `redact()` cleans anything
headed for a log, and `tests/test_privacy.py` asserts the refusals, including that no flag
turns a credential into an allow.

THE CLASSES. Coarse on purpose: a taxonomy with twenty classes gets used wrongly, and the
distinctions that matter are few.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .policy import Decision, Outcome


class Data(str, Enum):
    PUBLIC = "public"          # already published, or generic reference material
    CODE = "code"              # source written for him, not yet public
    PERSONAL = "personal"      # his identity, contacts, calendar, money, health
    EMOTIONAL = "emotional"    # what he disclosed about how he feels
    MEMORY = "memory"          # journals, world memory, conversation logs
    CREDENTIAL = "credential"  # keys, tokens, passwords, card numbers


class Dest(str, Enum):
    LOCAL = "local"                      # this machine, this process
    PRIVATE_REPO = "private_repo"        # a private repo he owns
    EXTERNAL_SERVICE = "external_service"  # any third-party API, model host, or SaaS
    PUBLIC_WEB = "public_web"            # anything the world can read


#: Classes that may never leave LOCAL, with or without permission.
NEVER_LEAVES = (Data.CREDENTIAL,)


@dataclass
class ShareDecision:
    outcome: Outcome
    why: str

    @property
    def allowed(self) -> bool:
        return self.outcome in (Outcome.ALLOW, Outcome.ALLOW_WITH_REVERT)


def may_share(data: Data, dest: Dest, *, permission_for_this_data: bool = False) -> ShareDecision:
    """The one gate. Called before anything leaves the process."""
    data, dest = Data(data), Dest(dest)

    if dest is Dest.LOCAL:
        # Local first: a credential is *supposed* to live here. The rule is that it never
        # LEAVES, not that it may not exist.
        return ShareDecision(Outcome.ALLOW, "stays on this machine")

    if data in NEVER_LEAVES:
        return ShareDecision(Outcome.REFUSE,
                             "credentials never leave the local machine — there is no flag for this")

    if dest is Dest.PRIVATE_REPO:
        return ShareDecision(Outcome.ALLOW, "a private repo he owns is inside his own boundary")

    if data is Data.PUBLIC:
        return ShareDecision(Outcome.ALLOW, "already public")

    # Everything else is his data leaving his boundary: his word is the only key.
    if permission_for_this_data:
        return ShareDecision(Outcome.ALLOW_WITH_REVERT,
                             "he gave explicit permission for this specific data; the share is recorded")
    return ShareDecision(Outcome.REFUSE,
                         f"{data.value} data may not go to {dest.value} without his explicit yes for it")


def may_send(*, data: Data, dest: Dest, permission_for_this_data: bool = False) -> bool:
    return may_share(data, dest, permission_for_this_data=permission_for_this_data).allowed


# --- redaction: what may appear in a log, a trace, an error or a report -------------

_PATTERNS = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<email>"),
    (re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"), "<phone>"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,})\b"), "<key>"),
    (re.compile(r"\b(?:AKIA[0-9A-Z]{16})\b"), "<key>"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "<number>"),
    (re.compile(r"(?i)\b(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+"), "<secret>"),
)


def redact(text: str) -> str:
    """Strip the shapes that must never be written down. Not a substitute for not logging
    them — a second line of defence for the case where someone logs a whole message."""
    out = text or ""
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)
    return out


def safe_for_log(obj):
    """Recursively redact strings inside dicts/lists before a trace is written."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: safe_for_log(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(safe_for_log(v) for v in obj)
    return obj


def audit_line(data: Data, dest: Dest, decision: ShareDecision) -> str:
    """One line per share attempt, for the record. Redacted by construction."""
    return (f"share data={Data(data).value} dest={Dest(dest).value} "
            f"outcome={decision.outcome.value} why={redact(decision.why)}")
