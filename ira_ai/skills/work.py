"""Four working faculties: divergent ideas, data profiling, code review, corpus quality.

Each is a *measurement* first and a generator second, because a generator with no measurement
cannot tell a good output from a plausible one. `creative_forge` therefore carries a diversity
guard — it scores how much its own ideas differ and says COLLAPSED when they do not — and
`training_core` refuses to call a corpus good without a duplication ratio beside its size.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .base import SkillSpec

SCAMPER = {
    "substitute": "what if {x} were replaced by something else?",
    "combine": "what if {x} were merged with an unrelated thing?",
    "adapt": "what already solves this in another field, and can it be borrowed?",
    "modify": "what if {x} were exaggerated, shrunk or inverted?",
    "put_to_other_use": "who else would want {x}, for a different job?",
    "eliminate": "what if {x} did not exist — what replaces it?",
    "reverse": "what if the goal were flipped: what would {x} look like backwards?",
}


def diverge(subject: str, techniques=None) -> list:
    """Generate without judging. Divergent and convergent are never mixed: filtering while
    generating produces five safe ideas."""
    keys = techniques or list(SCAMPER)
    return [{"technique": k, "idea": SCAMPER[k].format(x=subject)} for k in keys if k in SCAMPER]


def _tokens(s: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", s.lower())}


def diversity(ideas) -> dict:
    """The guard. If every idea is the same idea reworded, the divergent phase failed and
    returning them as 'options' would be a lie."""
    texts = [i["idea"] if isinstance(i, dict) else str(i) for i in ideas]
    if len(texts) < 2:
        return {"mean_overlap": 1.0, "verdict": "TOO FEW"}
    overlaps = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = _tokens(texts[i]), _tokens(texts[j])
            overlaps.append(len(a & b) / max(1, len(a | b)))
    mean = sum(overlaps) / len(overlaps)
    return {"mean_overlap": round(mean, 3),
            "verdict": "COLLAPSED" if mean > 0.5 else ("AT RISK" if mean > 0.3 else "DIVERSE")}


def profile(values) -> dict:
    """Descriptive statistics that do not lie about their own shape."""
    vals = [v for v in values if v is not None]
    nulls = len(values) - len(vals)
    if not vals:
        return {"n": 0, "nulls": nulls, "note": "no data"}
    vals_sorted = sorted(vals)
    n = len(vals)
    mean = sum(vals) / n
    sd = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0

    def q(p):
        k = (n - 1) * p
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        return vals_sorted[lo] + (vals_sorted[hi] - vals_sorted[lo]) * (k - lo)
    q1, q3 = q(0.25), q(0.75)
    iqr = q3 - q1
    outliers = [v for v in vals if iqr > 0 and (v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr)]
    skewed = abs(mean - q(0.5)) > 0.2 * (sd or 1)
    return {"n": n, "nulls": nulls, "mean": round(mean, 4), "median": round(q(0.5), 4),
            "sd": round(sd, 4), "min": min(vals), "max": max(vals),
            "iqr": round(iqr, 4), "outliers": len(outliers),
            "use_median": bool(skewed or outliers),
            "note": "report the median: the mean is pulled by the tail" if (skewed or outliers) else "mean is safe"}


def correlate(x, y) -> float:
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    if n < 3:
        return 0.0
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    num = sum((a - mx) * (b - my) for a, b in pairs)
    den = (sum((a - mx) ** 2 for a, _ in pairs) * sum((b - my) ** 2 for _, b in pairs)) ** 0.5
    return round(num / den, 4) if den else 0.0


SECRET_PATTERNS = (
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{16,}"
                r"|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "hardcoded credential"),
    (re.compile(r"(?i)\b(?:password|secret|token|api[_-]?key)\s*[:=]\s*['\"][^'\"]{4,}"), "secret in a literal"),
    (re.compile(r"\beval\s*\("), "eval()"),
    (re.compile(r"\bexec\s*\("), "exec()"),
    (re.compile(r"os\.system\s*\("), "os.system()"),
    (re.compile(r"subprocess\.[a-z_]+\([^)]*shell\s*=\s*True"), "shell=True"),
    (re.compile(r"SELECT\s+.*\+\s*.*FROM", re.I), "SQL built by concatenation"),
)
DANGEROUS = {"hardcoded credential", "secret in a literal", "eval()", "exec()", "os.system()",
             "shell=True", "SQL built by concatenation"}


def review_code(source: str) -> dict:
    """Findings first, and a hard/soft split: a hardcoded key is not the same class of problem
    as a long function, and a review that flattens them is a review nobody acts on."""
    findings = []
    for pat, label in SECRET_PATTERNS:
        for m in pat.finditer(source):
            findings.append({"kind": label, "severity": "hard" if label in DANGEROUS else "soft",
                             "at": m.start()})
    branches = len(re.findall(r"\b(if|elif|for|while|except|and|or)\b", source))
    lines = sum(1 for line in source.splitlines() if line.strip())
    complexity = 1 + branches
    if complexity > 15:
        findings.append({"kind": "high branching complexity", "severity": "soft", "at": 0})
    return {"findings": findings, "hard": sum(1 for f in findings if f["severity"] == "hard"),
            "soft": sum(1 for f in findings if f["severity"] == "soft"),
            "lines": lines, "complexity": complexity,
            "verdict": "BLOCK" if any(f["severity"] == "hard" for f in findings) else "OK"}


def profile_corpus(text: str) -> dict:
    """Is this corpus worth training on? Size is the least interesting number here."""
    chars = len(text)
    if not chars:
        return {"chars": 0, "verdict": "EMPTY"}
    counts = Counter(text)
    entropy = -sum((c / chars) * math.log2(c / chars) for c in counts.values())
    words = re.findall(r"\S+", text)
    dup = 1.0 - (len(set(words)) / max(1, len(words)))
    longest_run = max((len(list(g)) for _, g in __import__("itertools").groupby(text)), default=0)
    verdict = ("REPETITIVE" if dup > 0.6 or longest_run > chars * 0.2 else
               "THIN" if chars < 100_000 else "USABLE")
    return {"chars": chars, "unique_chars": len(counts), "entropy_bits": round(entropy, 3),
            "words": len(words), "duplicate_ratio": round(dup, 3),
            "longest_repeat_run": longest_run, "verdict": verdict}


def _selftest():
    r = []
    ideas = diverge("the memory system")
    r.append(("seven techniques fire", len(ideas) == 7))
    dv = diversity(ideas)
    r.append(("the guard judges a real spread", dv["verdict"] in ("DIVERSE", "AT RISK")))
    same = [{"idea": "the same idea again and again"}] * 4
    r.append(("the guard catches a collapse", diversity(same)["verdict"] == "COLLAPSED"))
    p = profile([1, 2, 3, 4, 100])
    r.append(("an outlier is counted", p["outliers"] >= 1))
    r.append(("a skewed set asks for the median", p["use_median"] is True))
    r.append(("nulls are counted, not dropped silently", profile([1, None, 3])["nulls"] == 1))
    r.append(("a tight set keeps the mean", profile([10, 11, 12, 13])["use_median"] is False))
    r.append(("correlation of a series with itself is 1", correlate([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0))
    r.append(("anti-correlation is negative", correlate([1, 2, 3], [3, 2, 1]) < 0))
    rv = review_code("key = 'ghp_abcdefghijklmnopqrstuvwxyz123456'")
    r.append(("a hardcoded key blocks", rv["verdict"] == "BLOCK" and rv["hard"] >= 1))
    r.append(("clean code passes", review_code("def f(x):\n    return x + 1\n")["verdict"] == "OK"))
    r.append(("shell=True is caught", review_code("subprocess.run(c, shell=True)")["hard"] >= 1))
    c = profile_corpus("the quick brown fox jumps over the lazy dog. " * 5)
    r.append(("corpus entropy is computed", c["entropy_bits"] > 0))
    r.append(("a repetitive corpus is called out", profile_corpus("a" * 1000)["verdict"] == "REPETITIVE"))
    r.append(("a thin corpus is called thin", profile_corpus("hello world")["verdict"] == "THIN"))
    return r


def _handler(payload: dict) -> str:
    op = payload.get("op", "diverge")
    if op == "diverge":
        ideas = diverge(payload.get("subject", "this problem"))
        dv = diversity(ideas)
        return f"{len(ideas)} ideas, spread {dv['verdict']} ({dv['mean_overlap']})"
    if op == "profile":
        p = profile(payload.get("values", []))
        return f"n={p.get('n')} median={p.get('median')} sd={p.get('sd')} outliers={p.get('outliers')} — {p.get('note')}"
    if op == "review":
        r = review_code(payload.get("source", ""))
        return f"review {r['verdict']}: {r['hard']} hard, {r['soft']} soft, complexity {r['complexity']}"
    c = profile_corpus(payload.get("text", ""))
    return (f"corpus {c.get('verdict')}: {c.get('chars')} chars, "
            f"entropy {c.get('entropy_bits')}, dup {c.get('duplicate_ratio')}")


def _postcondition(out: str) -> bool:
    return any(k in out for k in ("ideas, spread", "n=", "review ", "corpus "))


SKILL = SkillSpec(
    name="work", version="2.0.0",
    description="Divergent ideas with a diversity guard, data profiling, code review, corpus quality.",
    matcher=lambda m: any(w in m.lower() for w in
                          ("idea", "brainstorm", "profile", "corpus", "review my code", "outlier")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest, tags=("work",),
)
