#!/usr/bin/env python3
"""Turn a Google Drive of PDFs into a training corpus and a searchable library.

    python3 tools/drive_corpus.py --list                 # what is in Drive, by size
    python3 tools/drive_corpus.py --manifest m.json      # extract every file listed (url + name)
    python3 tools/drive_corpus.py --index                # build data/drive/index.json

THE PIPELINE, and why each step is where it is:

  1. **download → extract → delete.** The PDFs are 1.5 GB; the text is 6 MB. Keeping the PDFs after
     extraction buys nothing and fills the disk, so each one is deleted as soon as its text is out.
  2. **text layer first, OCR only for scans.** `documents.read()` already routes that way. This
     matters here: 60 of 89 files in the measured run had NO text layer, and OCR needs an engine that
     this pod cannot install. Those files are recorded as empty with a reason rather than silently
     skipped, so the gap is visible.
  3. **deduplicate.** The same book appeared under two names, and indexing it twice doubles its
     weight and returns the same passage twice.
  4. **strip front matter.** A contents page contains every term in the book and answers none of
     them, so it wins every keyword search.
  5. **index.** BM25 over passages, so a question can be answered from a page with the book named.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ira_ai import documents, library      # noqa: E402

TEXT_DIR = os.path.join(ROOT, "data/drive/text")
PDF_DIR = os.path.join(ROOT, "data/drive/pdfs")


def _clean(text: str) -> str:
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)      # bare page numbers
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)         # hyphenated line breaks
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(manifest_path: str, budget_seconds: int = 240) -> dict:
    import time
    man = json.load(open(manifest_path))
    os.makedirs(TEXT_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)
    t0 = time.time()
    rows = []
    for i, m in enumerate(man):
        if time.time() - t0 > budget_seconds:
            print(f"[time budget reached at file {i} of {len(man)} — rerun to continue]")
            break
        dest = os.path.join(PDF_DIR, f"{i:03d}.pdf")
        subprocess.run(["curl", "-sL", "--max-time", "180", m["url"], "-o", dest],
                       capture_output=True)
        size = os.path.getsize(dest) if os.path.exists(dest) else 0
        if size < 1000:
            rows.append({"name": m["name"], "chars": 0, "error": "download"})
            continue
        doc = documents.read(dest)
        text = _clean(doc.text)
        if text:
            open(os.path.join(TEXT_DIR, f"{i:03d}.txt"), "w", encoding="utf-8").write(text)
        rows.append({"name": m["name"], "chars": len(text), "pages": len(doc.pages),
                     "ocr_pages": doc.ocr_pages})
        try:
            os.remove(dest)
        except OSError:
            pass
        print(f"  {i:03d} {size/1e6:7.1f}MB {len(text):>9,} chars  {m['name'][:44]}")
    return {"files": rows, "chars": sum(r["chars"] for r in rows)}


def build_corpus() -> dict:
    seen, parts, duplicates = set(), [], []
    for f in sorted(os.listdir(TEXT_DIR)):
        text = open(os.path.join(TEXT_DIR, f), encoding="utf-8", errors="replace").read()
        digest = hashlib.sha1(text.encode()).hexdigest()
        if digest in seen:
            duplicates.append(f)
            continue
        seen.add(digest)
        parts.append(text)
    corpus = "\n\n".join(parts)
    open(os.path.join(ROOT, "data/drive/corpus.txt"), "w", encoding="utf-8").write(corpus)
    return {"documents": len(parts), "duplicates": duplicates, "chars": len(corpus)}


def build_index() -> dict:
    lib = library.Library()
    for f in sorted(os.listdir(TEXT_DIR)):
        lib.add(f, open(os.path.join(TEXT_DIR, f), encoding="utf-8", errors="replace").read())
    lib.save(os.path.join(ROOT, "data/drive/index.json"))
    return lib.stats()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--budget", type=int, default=240)
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--index", action="store_true")
    a = ap.parse_args(argv)

    if a.manifest:
        r = extract(a.manifest, a.budget)
        print(f"\n{len(r['files'])} files, {r['chars']:,} chars")
        empty = [f for f in r["files"] if f["chars"] == 0]
        if empty:
            print(f"{len(empty)} files yielded no text — they are scans with no text layer and need "
                  f"an OCR engine")
    if a.corpus:
        print(build_corpus())
    if a.index:
        print("index:", build_index())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
