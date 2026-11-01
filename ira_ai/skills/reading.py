"""Reading pictures and documents as a skill — "what does this say?" answered, not guessed."""
from __future__ import annotations

import re

from .. import documents, ocr
from .base import SkillSpec

PATH_RE = re.compile(r"(/[\w./-]+\.(?:png|jpe?g|webp|bmp|tiff?|gif|pdf|txt|md))", re.I)


def _op(message: str) -> str:
    m = (message or "").lower()
    if "pdf" in m:
        return "pdf"
    if any(w in m for w in ("can you read", "do you read", "ocr", "capable")):
        return "capability"
    return "read"


def _handler(payload: dict) -> str:
    message = payload.get("message", "")
    op = payload.get("op") or _op(message)
    if op == "capability":
        return documents.describe()
    path = payload.get("path") or (PATH_RE.search(message).group(1) if PATH_RE.search(message) else "")
    if not path:
        return ("Give me a file path and I will read it — a picture, a scanned page or a PDF. "
                + ocr.describe())
    doc = documents.read(path, lang=payload.get("lang", "eng"))
    if not doc.ok:
        return f"could not read {path}: {doc.error}"
    if not doc.text:
        routes = ", ".join(f"p{p.number}:{p.route}" for p in doc.pages) or "no pages"
        return f"{path} had no readable text ({routes})."
    head = doc.text if len(doc.text) <= 600 else doc.text[:600] + "…"
    via = f" (OCR on {doc.ocr_pages} page(s), confidence {doc.confidence:.2f})" if doc.ocr_pages else ""
    return f"{path}{via}:\n{head}"


def _postcondition(out: str) -> bool:
    return bool(out) and ("read" in out.lower() or "ocr" in out.lower() or "text" in out.lower())


def _selftest():
    r = []
    r.append(("the capability is described", "document" in documents.describe().lower()))
    r.append(("ocr says whether an engine exists", isinstance(ocr.available(), bool)))
    r.append(("no engine is explained, not hidden",
              ocr.available() or "install" in ocr.INSTALL_HINT.lower()))
    r.append(("an unknown extension is refused", _refused("/tmp/x.zzz")))
    r.append(("a missing file is reported", "no such file" in documents.read("/tmp/nope.png").error))
    r.append(("clean() repairs a hyphen break", ocr.clean("pack-\ning") == "packing"))
    r.append(("the handler answers a capability question", _postcondition(_handler({"op": "capability"}))))
    return r


def _refused(path: str) -> bool:
    d = documents.read(path)
    return (not d.ok) or d.kind == "unknown"


SKILL = SkillSpec(
    name="reading",
    version="1.0",
    description="read text out of pictures, scans and PDFs — text layer first, OCR only for scans",
    matcher=lambda m: any(w in m.lower() for w in
                          ("read this image", "read the image", "what does this say", "extract text",
                           "read the pdf", "read this pdf", "scan this", "ocr", "what does it say",
                           "read this file", "text in this image")),
    handler=_handler,
    postcondition=_postcondition,
    selftest=_selftest,
)
