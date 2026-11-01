"""Byte-level tokenizer — no vocabulary file, no OOV, no dependency.

WHY byte level, and not BPE on day one. A byte tokenizer is 256 symbols, deterministic,
and it cannot fail on a script, an emoji or a code file. That makes the first milestone
honest: every loss number is comparable to a bigram over the same 256 symbols, with no
tokenizer confound. BPE is the next step and it has a bar to clear first -- see
`ira_ai/baselines.py`: a model that cannot beat a bigram over bytes has no business
being handed a larger vocabulary to hide in.
"""
from __future__ import annotations


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(ids) -> str:
    return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def vocab_size() -> int:
    return 256
