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

from .policy import Outcome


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

_CREDENTIAL_SIGNAL = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16})\b"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+"
)
_IDENTIFIER_SIGNALS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"),
    re.compile(r"\b\d{12}\b"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),
)
_LOCATION_SIGNALS = (
    re.compile(r"(?i)\b(?:home\s+address|street\s+address|address|live\s+at|lives\s+at)\s*[:=]?\s*"
               r"\d{1,6}[A-Za-z]?\s+[A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,4}\s+"
               r"(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd)\b"),
    re.compile(r"(?i)\b(?:pin|postal)\s*(?:code)?\s*[:#-]?\s*[1-9]\d{5}\b"),
    re.compile(r"\b-?\d{1,2}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}\b"),
)
_CODE_SIGNAL = re.compile(
    r"(?is)```|\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bimport\s+\w+|"
    r"\bfrom\s+\S+\s+import\b|\b(?:const|let|var)\s+\w+\s*=|"
    r"\b(?:SELECT|INSERT|UPDATE)\s+\w+\b|"
    r"\b(?:my\s+code|source\s+code|code\s+review)\b"
)
_MEMORY_SIGNAL = re.compile(
    r"(?i)\b(?:remember when|last time we|our conversation|my journal|my diary|"
    r"memory about me|what did i (?:say|tell|ask|mention)|remember our chat)\b"
)
_EMOTIONAL_SIGNAL = re.compile(
    r"(?i)\b(?:i feel|i am feeling|i'm feeling|i was feeling|my mood|my feelings|"
    r"my mental health|i'm scared|i am scared|i'm sad|i am sad|i'm anxious|i am anxious|"
    r"i'm depressed|i am depressed|i'm overwhelmed|i am overwhelmed|i'm stressed|i am stressed)\b"
)
_PERSONAL_SIGNAL = re.compile(
    r"(?i)\b(?:my|mine|our|ours|myself|i am|i'm|i have|i was|we are|we're)\b"
)


def classify_text(text: str) -> Data:
    """Conservatively classify text before it is sent to an external service.

    This is a conservative pattern-based heuristic, not a full sensitive-data detector.  It
    recognises common personal identifiers and first-person/private-context language.  Text that
    does not match those signals is treated as public reference material, so deployments handling
    arbitrary user content should add a review/consent step rather than relying on this alone.
    """
    if not isinstance(text, str):
        return Data.PERSONAL
    if _CREDENTIAL_SIGNAL.search(text) or _SECRET_ASSIGNMENT.search(text):
        return Data.CREDENTIAL
    if _CODE_SIGNAL.search(text):
        return Data.CODE
    if _MEMORY_SIGNAL.search(text):
        return Data.MEMORY
    if _EMOTIONAL_SIGNAL.search(text):
        return Data.EMOTIONAL
    if (any(pattern.search(text) for pattern in (*_IDENTIFIER_SIGNALS, *_LOCATION_SIGNALS))
            or _PERSONAL_SIGNAL.search(text)):
        return Data.PERSONAL
    return Data.PUBLIC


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
