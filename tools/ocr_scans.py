#!/usr/bin/env python3
"""OCR the scans — the files that came back empty because they have no text layer.

    python3 tools/ocr_scans.py --report          # which files still have no text
    python3 tools/ocr_scans.py --run --budget 240 # OCR as many as fit in the time budget

Half of Aryan's Drive is photographs of pages: handwritten notes, printed handouts, exam papers.
A text layer does not exist in those files, so `documents.read()` returns nothing and the file is
recorded as empty. This is the pass that fills them in.

WHY IT IS SEPARATE FROM THE MAIN EXTRACTION. OCR costs seconds per page where a text layer costs
milliseconds per document. Running it over everything would be an hour of work to recover text that
was already there. So it runs only over the files that are actually empty, and it is resumable: a
file whose text is already on disk is skipped.

THE ENGINE, and a real bug it took to find it: onnxruntime's default thread pool exhausted this
pod's memory on every read (std::bad_alloc at 308 MB RSS with 2 GB free). With OMP_NUM_THREADS=1 the
same engine reads the same image correctly. That is now set inside the backend, so callers do not
have to know.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("OMP_NUM_THREADS", "1")       # before onnxruntime is imported anywhere
os.environ.setdefault("ORT_NUM_THREADS", "1")

# THE ACTUAL CAUSE of every OCR failure in this pod, found after blaming memory twice:
# RLIMIT_AS (soft) is 1.5 GB of VIRTUAL address space per process, while `free` reports 2 GB. An
# engine that maps its models plus a page render crosses 1.5 GB of address space and malloc fails —
# which reads as "out of memory" while 2 GB is free. The HARD limit is unlimited, so the soft limit
# can simply be raised. Doing that here rather than in the library, because it is a property of the
# machine, not of the code.
try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
    if _soft != resource.RLIM_INFINITY:
        resource.setrlimit(resource.RLIMIT_AS, (_hard, _hard))
        print(f"[raised RLIMIT_AS from {_soft/1e9:.2f} GB to the hard limit]")
except Exception as _e:
    print(f"[could not raise RLIMIT_AS: {_e}]")

from ira_ai import ocr                 # noqa: E402

TEXT_DIR = os.path.join(ROOT, "data/drive/text")
PDF_DIR = os.path.join(ROOT, "data/drive/pdfs")
STATE = os.path.join(ROOT, "data/drive/ocr_state.json")


def empty_files(manifest_path: str) -> list:
    """Files with no extracted text. A file counts as empty when its .txt is missing or tiny."""
    man = json.load(open(manifest_path))
    out = []
    for i, m in enumerate(man):
        path = os.path.join(TEXT_DIR, f"{i:03d}.txt")
        size = os.path.getsize(path) if os.path.exists(path) else 0
        if size < 500:
            out.append((i, m))
    return out


def ocr_file(i: int, m: dict, dpi: int = 150) -> dict:
    import pymupdf

    dest = os.path.join(PDF_DIR, f"{i:03d}.pdf")
    os.makedirs(PDF_DIR, exist_ok=True)
    subprocess.run(["curl", "-sL", "--max-time", "180", m["url"], "-o", dest], capture_output=True)
    if not os.path.exists(dest) or os.path.getsize(dest) < 1000:
        # The Drive download links are presigned and expire after about an hour, so a run started
        # the next day fails on every file. That is a stale link, not a broken document — say so,
        # because "download failed" sent me looking at the wrong thing once already.
        return {"i": i, "name": m["name"], "chars": 0,
                "error": "stale download link — refresh the manifest"}

    import gc
    pdf = pymupdf.open(dest)
    pages, confs = [], []
    for page in pdf:
        # One page at a time, and free it before the next. A 150 DPI render of a full page plus the
        # engine's own buffers is more than this pod will give back to back; releasing explicitly
        # between pages is what keeps a long document from failing on page 4.
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        tmp = f"/tmp/_ocr_{os.getpid()}.png"
        pix.save(tmp)
        del pix
        gc.collect()
        r = ocr.read(tmp)
        try:
            os.remove(tmp)
        except OSError:
            pass
        if r.ok and r.text.strip():
            pages.append(r.text.strip())
            confs.append(r.confidence)
        gc.collect()
    pdf.close()
    try:
        os.remove(dest)
    except OSError:
        pass

    text = "\n\n".join(pages)
    if text:
        open(os.path.join(TEXT_DIR, f"{i:03d}.txt"), "w", encoding="utf-8").write(text)
    return {"i": i, "name": m["name"], "chars": len(text), "pages": len(pages),
            "confidence": round(min(confs), 3) if confs else 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data/drive/manifest-all.json"))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--budget", type=int, default=240)
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args(argv)

    if not os.path.exists(a.manifest):
        print(f"no manifest at {a.manifest} — it needs name/url pairs for every Drive file")
        return 2

    todo = empty_files(a.manifest)
    print(f"{len(todo)} file(s) have no usable text")
    if a.report or not a.run:
        for i, m in todo[:20]:
            print(f"  {i:03d}  {m['name'][:60]}")
        return 0

    if not ocr.available():
        print("no OCR engine installed — " + ocr.INSTALL_HINT)
        return 1

    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": {}, "failed": {}}
    t0 = time.time()
    done_now = 0
    for i, m in todo:
        if str(i) in state["done"]:
            continue
        if time.time() - t0 > a.budget:
            print(f"[budget reached — {done_now} file(s) this run; rerun to continue]")
            break
        r = ocr_file(i, m, a.dpi)
        if r["chars"] > 0:
            state["done"][str(i)] = r
        else:
            state["failed"][str(i)] = r
        done_now += 1
        print(f"  {i:03d} {r['chars']:>7,} chars  conf {r.get('confidence', 0):.2f}  {m['name'][:44]}")
        json.dump(state, open(STATE, "w"), indent=1)

    total = sum(v["chars"] for v in state["done"].values())
    print(f"\n{len(state['done'])} file(s) recovered, {total:,} chars added, "
          f"{len(state['failed'])} still empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
