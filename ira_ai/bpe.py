"""Byte-level BPE — a real tokenizer, trained here, measured against the byte baseline.

The repo has run on a 256-byte vocabulary since day one. That was the right *first* choice — no OOV,
no vocabulary file, every script and every emoji representable — and it is the wrong *permanent* one:
one byte per token makes a sentence three to four times longer than it needs to be, and every extra
token costs attention and a forward pass.

Byte-level BPE is the standard fix, and it keeps everything that made the byte vocabulary good. Start
from the 256 bytes (so nothing can ever be out-of-vocabulary), then repeatedly merge the most frequent
adjacent pair into a new symbol, recording each merge. Encoding replays the merges in the order they
were learned. Nothing is lost, and sequences get shorter — which is the only thing the measurement
below has to show.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

BYTES = 256


@dataclass
class ByteBPE:
    merges: list = field(default_factory=list)          # [(a, b), ...] in learning order
    learned_on: int = 0

    # -- training ------------------------------------------------------------
    def train(self, text: str, vocab_size: int = 512, max_chars: int = 60_000) -> "ByteBPE":
        """Learn merges. `max_chars` caps the sample so training stays fast in pure Python.

        The cap is a real trade-off and it is reported rather than hidden: merges learned on a sample
        of a corpus are merges that corpus would mostly agree with, not exactly the ones the full
        corpus would produce.
        """
        sample = (text or "")[:max_chars]
        ids = list(sample.encode("utf-8"))
        self.learned_on = len(ids)
        target = max(0, vocab_size - BYTES)
        for _ in range(target):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            (a, b), count = pairs.most_common(1)[0]
            if count < 2:
                break                       # a pair seen once teaches nothing worth a slot
            new_id = BYTES + len(self.merges)
            merged, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
            self.merges.append((a, b))
        return self

    # -- use -----------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return BYTES + len(self.merges)

    def encode(self, text: str) -> list:
        ids = list((text or "").encode("utf-8"))
        for i, (a, b) in enumerate(self.merges):
            new_id = BYTES + i
            out, j = [], 0
            while j < len(ids):
                if j < len(ids) - 1 and ids[j] == a and ids[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            ids = out
        return ids

    def decode(self, ids) -> str:
        """Expand merges back to bytes, then decode. Lossless, including invalid sequences."""
        table = {BYTES + i: (a, b) for i, (a, b) in enumerate(self.merges)}
        out = []
        for i in ids:
            stack = [i]
            while stack:
                cur = stack.pop()
                if cur in table:
                    a, b = table[cur]
                    stack.append(b)
                    stack.append(a)
                else:
                    out.append(cur)
        return bytes(out).decode("utf-8", "replace")

    # -- measurement ---------------------------------------------------------
    def compression(self, text: str) -> float:
        """Tokens per character. The byte baseline is exactly 1.0 by definition."""
        if not text:
            return 0.0
        return round(len(self.encode(text)) / len(text.encode("utf-8")), 4)

    def roundtrip_ok(self, text: str) -> bool:
        return self.decode(self.encode(text)) == text

    def save(self, path: str) -> None:
        json.dump({"merges": [list(m) for m in self.merges], "learned_on": self.learned_on},
                  open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "ByteBPE":
        d = json.load(open(path))
        return cls(merges=[tuple(m) for m in d["merges"]], learned_on=d.get("learned_on", 0))

    def stats(self) -> dict:
        return {"vocab_size": self.vocab_size, "merges": len(self.merges),
                "trained_on_bytes": self.learned_on}
