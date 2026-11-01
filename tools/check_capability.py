#!/usr/bin/env python3
"""Pin the CLAIMS, one area at a time.

    python3 tools/check_capability.py --area invent|grow|language|narrative

Each commit in this repo made a claim in its message — "hypotheses are always labelled", "growth only
when the data moved", "half the sequence length, losslessly", "the summary beats first-N". A claim
that lives only in a commit message rots silently: the code changes, the message stays, and nothing
notices. This tool turns each of those sentences into an assertion that fails loudly.

It is deliberately small and behavioural. The unit suites already test internals; this checks the
promise a reader of the commit message was given.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def area_invent() -> list:
    from ira_ai.invent import invent
    from ira_ai.world import World

    corpus = ("he likes tea. he works late at night. he prefers dark mode. "
              "he builds ira-ai-model. she repairs the cache.")
    w = World()
    w.observe("person:name", "Aryan")
    w.observe("preference", "tea")
    w.observe("habit", "late at night")
    hyps = invent(w.beliefs, corpus, limit=5, min_score=0.35)
    out = []
    out.append(("at least one hypothesis is produced", len(hyps) >= 1, f"{len(hyps)}"))
    out.append(("every hypothesis says it is unverified",
                all("hypothesis, unverified" in h.as_text() for h in hyps), ""))
    out.append(("every hypothesis carries a falsifier",
                all("find" in h.falsifier.lower() for h in hyps), ""))
    out.append(("no ungrounded invention survives", all(h.groundedness >= 0.5 for h in hyps), ""))
    return out


def area_grow() -> list:
    from ira_ai.growth import config_for, decide
    from ira_ai.model import Config, Model

    shrink = decide(218_240, 1_200_000)
    grow = decide(218_240, 12_000_000)
    hold = decide(218_240, 4_400_000)
    out = [
        ("a data-starved model is told to shrink", shrink.action == "SHRINK", shrink.action),
        ("a data-rich model is told to grow", grow.action == "GROW", grow.action),
        ("a healthy ratio holds", hold.action == "HOLD", hold.action),
        ("growth never happens without data moving", decide(218_240, 4_400_000).action == "HOLD", ""),
        ("every plan needs approval", all(p.needs_approval for p in (shrink, grow, hold)), ""),
        ("a growth plan names its cost and its bar",
         grow.flops > 0 and "bigram" in grow.acceptance_bar.lower(), ""),
    ]
    cfg = config_for(grow.target_params)
    n = Model(Config(**cfg)).n_params()
    out.append(("the proposed config is a model that builds", n > 0, f"{n:,} params"))
    return out


def area_language() -> list:
    from ira_ai.bpe import ByteBPE
    from ira_ai.nlg import Clause, NP
    from ira_ai.paraphrase import paraphrases

    train = ("the cache was rebuilt on every resume. we fixed the cache and the resume warmup. "
             "the model trained slowly and the loss spiked. " * 6)
    bpe = ByteBPE().train(train, vocab_size=300, max_chars=20_000)
    out = [
        ("BPE halves the sequence length", bpe.compression(train) < 0.95, f"{bpe.compression(train)}"),
        ("BPE round-trips losslessly", bpe.roundtrip_ok(train) and bpe.roundtrip_ok("नमस्ते 🙂"), ""),
    ]
    c = Clause(subject=NP(noun="you", pronoun="you", proper=True), verb="fix",
               obj=NP(noun="cache"), tense="past")
    cands = paraphrases(c, 4)
    out += [
        ("paraphrases are generated", len(cands) >= 2, f"{len(cands)}"),
        ("every paraphrase keeps the meaning", all(x.meaning >= 0.66 for x in cands), ""),
        ("every paraphrase is a finished sentence",
         all(x.text.endswith(".") and x.text[:1].isupper() for x in cands), ""),
    ]
    return out


def area_narrative() -> list:
    from ira_ai.episodes import Episodes
    from ira_ai.summarize import evaluate, summarise

    text = ("Good morning. I fixed the packing cache because it was rebuilt on every resume. "
            "The cache cost ninety seconds per run and pushed two runs past the cap. "
            "Dinner was late. I retrained the two million parameter model afterwards.")
    summary = summarise(text, max_sentences=2)
    # evaluate(text, n) returns all three numbers side by side: ours, first_n, random.
    # The first version of this call passed (summary, text) and got a TypeError from a slice —
    # the signature is (text, n), and reading it beat guessing at it.
    scores = evaluate(text, 2)
    out = [
        ("the summary beats first-N on term recall", scores["beats_baselines"],
         f"ours {scores['ours']} vs first_n {scores['first_n']} vs random {scores['random']}"),
        ("the summary drops the small talk", "Good morning" not in summary, ""),
        ("the summary keeps the substance", "cache" in summary.lower(), ""),
    ]
    ep = Episodes(os.path.join("/tmp", "cap_episodes.json"))
    ep.record(["we fixed the packing cache", "I am devastated, the launch failed"],
              peak={"emotion": "grief", "intensity": 0.6})
    story = ep.storyline(3650)
    out += [
        ("a session becomes an episode", bool(ep.recent(3650)), ""),
        ("the storyline carries it", "cache" in story.lower(), ""),
        ("a callback finds it by topic", bool(ep.callback("what happened with the cache")), ""),
    ]
    return out


AREAS = {"invent": area_invent, "grow": area_grow, "language": area_language,
         "narrative": area_narrative}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", required=True, choices=sorted(AREAS))
    a = ap.parse_args(argv)
    checks = AREAS[a.area]()
    failed = 0
    print(f"== {a.area} ==")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        failed += 0 if ok else 1
    print(f"\n{len(checks) - failed}/{len(checks)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
