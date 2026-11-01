#!/usr/bin/env python3
"""Fetch the chat corpus — the two public instruction sets, reproducibly.

    python3 tools/fetch_chat_corpus.py --out data/chat/all.json --pages 120

Two sources, both public and both instruction→response:
  databricks/databricks-dolly-15k   11,761 usable pairs
  tatsu-lab/alpaca                   9,695 usable pairs

Rows come from HuggingFace's datasets-server, 100 per request. The endpoint is public and needs no
key, which is why this is safe to run on a CI runner: nothing of Aryan's is uploaded, only public
rows are downloaded.

The output is deliberately a flat JSON list of {"i","a"} so a training run needs no dataset library.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

SOURCES = [
    ("databricks/databricks-dolly-15k", "default", "train"),
    ("tatsu-lab/alpaca", "default", "train"),
]
PAGE = 100


def _rows(dataset: str, config: str, split: str, offset: int) -> list:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                "offset": offset, "length": PAGE})
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    with urllib.request.urlopen(url, timeout=60) as fh:
        return json.load(fh).get("rows", [])


def _pair(row: dict):
    row = row.get("row", row)
    instr = (row.get("instruction") or "").strip().replace("\n", " ")
    resp = (row.get("response") or row.get("output") or "").strip().replace("\n", " ")
    if len(instr) < 8 or len(resp) < 8:
        return None
    return {"i": instr[:300], "a": resp[:600]}


def fetch(pages: int = 120) -> list:
    out, seen = [], set()
    for dataset, config, split in SOURCES:
        got = 0
        for page in range(pages):
            try:
                rows = _rows(dataset, config, split, page * PAGE)
            except Exception as e:                       # network flake on one page is not fatal
                print(f"  {dataset} page {page}: {e}", file=sys.stderr)
                continue
            if not rows:
                break
            for r in rows:
                p = _pair(r)
                if p and p["a"] not in seen:
                    seen.add(p["a"])
                    out.append(p)
                    got += 1
        print(f"{dataset}: {got} pairs")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/chat/all.json")
    ap.add_argument("--pages", type=int, default=120)
    a = ap.parse_args(argv)
    pairs = fetch(a.pages)
    if not pairs:
        print("no pairs fetched — refusing to write an empty corpus", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(pairs, fh)
    chars = sum(len(p["i"]) + len(p["a"]) for p in pairs)
    print(f"wrote {a.out}: {len(pairs)} pairs, {chars:,} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
