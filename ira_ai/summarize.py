"""Summarisation without a model that can write — extractive, scored, and measured.

The gap this fills: she could remember facts and a mood, but not *what happened*. A narrative needs a
summary, and the chat model here cannot write one. So the summary is **extractive**: pick the
sentences that carry the session, and prove the picking is better than a baseline rather than
asserting it.

Three signals, because one is always wrong on its own:

  * **centrality** — TF-IDF cosine to the document centroid. A sentence that shares rare words with
    the rest is usually the one the session is about. Pure frequency picks boilerplate; pure rarity
    picks the one weird sentence.
  * **position** — the first and last sentences of a stretch carry disproportionate weight in real
    conversation, so they get a small bonus. Small, because "the first thing said" is often a greeting.
  * **salience** — a sentence in a stretch that had an emotional peak is more likely to be the thing
    remembered. This is the one that makes a *personal* summary different from a generic one.

The bar is measured, not claimed: term recall against (a) the first N sentences and (b) a random N.
A summariser that cannot beat "take the first few lines" is not a summariser.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field

STOP = set("""a an the is are was were be been being of to in on at for with from by as and or but if
then than that this these those it its i you he she they we me my your our their what which who whom
so do does did have has had can could will would should may might must not no just really very""".split())


def words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if w not in STOP and len(w) > 2]


def sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) > 2]


@dataclass
class Scored:
    text: str
    score: float
    centrality: float = 0.0
    position: float = 0.0
    salience: float = 0.0
    index: int = 0


def _idf(sents: list) -> dict:
    n = max(1, len(sents))
    df = Counter()
    for s in sents:
        for w in set(words(s)):
            df[w] += 1
    return {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}


def score_sentences(text: str, salience: dict | None = None) -> list:
    """Score every sentence. `salience` maps a sentence index to [0,1] emotional weight."""
    sents = sentences(text)
    if not sents:
        return []
    idf = _idf(sents)
    vecs = []
    for s in sents:
        ws = words(s)
        vecs.append(Counter(ws))
    centroid = Counter()
    for v in vecs:
        for w, c in v.items():
            centroid[w] += c
    def cos(v: Counter) -> float:
        num = sum(v[w] * centroid[w] * idf.get(w, 1.0) ** 2 for w in v)
        dn = math.sqrt(sum((v[w] * idf.get(w, 1.0)) ** 2 for w in v) or 1.0)
        dc = math.sqrt(sum((centroid[w] * idf.get(w, 1.0)) ** 2 for w in centroid) or 1.0)
        return num / (dn * dc) if dn and dc else 0.0
    out = []
    n = len(sents)
    for i, s in enumerate(sents):
        central = cos(vecs[i])
        # position: first and last get a nudge, decaying with distance from the edges
        pos = max(0.15 * (1.0 - i / max(1, n)), 0.15 * (1.0 - (n - 1 - i) / max(1, n)))
        sal = float((salience or {}).get(i, 0.0))
        # brevity: a sentence that is far longer than average has to be more central to win
        length_pen = 1.0 / (1.0 + max(0.0, (len(s.split()) - 25) / 25.0))
        score = (0.62 * central + 0.18 * pos + 0.20 * sal) * length_pen
        out.append(Scored(s, round(score, 5), round(central, 4), round(pos, 4), round(sal, 3), i))
    return out


def summarise(text: str, max_sentences: int = 3, salience: dict | None = None) -> str:
    """The highest-scoring sentences, restored to their original order so it still reads."""
    scored = score_sentences(text, salience)
    if not scored:
        return ""
    top = sorted(scored, key=lambda s: -s.score)[:max_sentences]
    return " ".join(s.text for s in sorted(top, key=lambda s: s.index))


# --- the bar -------------------------------------------------------------------
def term_recall(summary: str, full: str) -> float:
    """Fraction of the document's weighted terms that survive the summary."""
    full_w = Counter(words(full))
    if not full_w:
        return 0.0
    got = set(words(summary))
    return sum(c for w, c in full_w.items() if w in got) / sum(full_w.values())


def first_n_baseline(text: str, n: int = 3) -> str:
    return " ".join(sentences(text)[:n])


def random_baseline(text: str, n: int = 3, seed: int = 0) -> str:
    s = sentences(text)
    rng = random.Random(seed)
    return " ".join(sorted(rng.sample(s, min(n, len(s))), key=s.index))


def evaluate(text: str, n: int = 3, salience: dict | None = None, seeds=range(8)) -> dict:
    """The three numbers side by side. A summary that cannot beat 'first N' is not a summary."""
    mine = summarise(text, n, salience)
    first = first_n_baseline(text, n)
    rand = sum(term_recall(random_baseline(text, n, seed=s), text) for s in seeds) / len(seeds)
    return {"ours": round(term_recall(mine, text), 4),
            "first_n": round(term_recall(first, text), 4),
            "random": round(rand, 4),
            "sentences_in": len(sentences(text)),
            "compression": round(len(mine) / max(1, len(text)), 3),
            "beats_baselines": (term_recall(mine, text) > term_recall(first, text)
                                and term_recall(mine, text) > rand)}
