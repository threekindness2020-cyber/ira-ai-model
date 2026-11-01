"""Reading a document — PDF, image, or plain text — and knowing which one you got.

The rule that makes this worth writing: **a PDF with a text layer must never be OCR'd.** OCR is a
lossy guess about pixels; a text layer is what the document actually says. So the order is always
text layer first, OCR only for pages that have no text (scans), and the result says which route each
page took so nobody has to guess later.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import ocr

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
TEXT_EXT = {".txt", ".md", ".csv", ".json", ".py", ".log"}
PDF_EXT = {".pdf"}

#: A page with fewer characters than this in its text layer is treated as a scan.
TEXT_LAYER_MIN_CHARS = 40


@dataclass
class Page:
    number: int
    text: str
    route: str                     # "text-layer" | "ocr" | "empty"
    confidence: float = 1.0
    notes: list = field(default_factory=list)


@dataclass
class Document:
    path: str
    kind: str                      # "pdf" | "image" | "text" | "unknown"
    pages: list = field(default_factory=list)
    ok: bool = True
    error: str = ""

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text).strip()

    @property
    def ocr_pages(self) -> int:
        return sum(1 for p in self.pages if p.route == "ocr")

    @property
    def confidence(self) -> float:
        """The weakest page decides: an average hides the one page that was guessed."""
        vals = [p.confidence for p in self.pages if p.route == "ocr"]
        return min(vals) if vals else 1.0

    def as_dict(self) -> dict:
        return {"path": self.path, "kind": self.kind, "ok": self.ok, "error": self.error,
                "pages": len(self.pages), "ocr_pages": self.ocr_pages,
                "confidence": round(self.confidence, 4),
                "chars": len(self.text)}


def kind_of(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in PDF_EXT:
        return "pdf"
    if ext in IMAGE_EXT:
        return "image"
    if ext in TEXT_EXT:
        return "text"
    return "unknown"


def _read_pdf(path: str, *, lang: str, dpi: int = 200) -> Document:
    import pymupdf

    doc = Document(path=path, kind="pdf")
    try:
        pdf = pymupdf.open(path)
    except Exception as e:
        return Document(path=path, kind="pdf", ok=False, error=f"{type(e).__name__}: {e}")
    for i, page in enumerate(pdf, start=1):
        try:
            layer = (page.get_text() or "").strip()
        except Exception:
            layer = ""
        if len(layer) >= TEXT_LAYER_MIN_CHARS:
            doc.pages.append(Page(i, layer, "text-layer"))
            continue
        # No usable text layer: this page is a picture of a page.
        pix = page.get_pixmap(dpi=dpi)
        img = pymupdf.Pixmap(pix, 0) if pix.alpha else pix
        tmp = f"/tmp/_ira_page_{os.getpid()}_{i}.png"
        img.save(tmp)
        result = ocr.read(tmp, lang=lang)
        try:
            os.remove(tmp)
        except OSError:
            pass
        if result.ok and result.text:
            doc.pages.append(Page(i, result.text, "ocr", result.confidence,
                                  result.preprocessing))
        elif not result.ok:
            doc.pages.append(Page(i, "", "empty", 0.0, [result.error[:200]]))
        else:
            doc.pages.append(Page(i, "", "empty"))
    pdf.close()
    return doc


def read(path: str, *, lang: str = "eng") -> Document:
    """Read a document. Routes by kind, and says which route each page took."""
    if not os.path.exists(path):
        return Document(path=path, kind=kind_of(path), ok=False, error=f"no such file: {path}")
    kind = kind_of(path)
    if kind == "pdf":
        return _read_pdf(path, lang=lang)
    if kind == "image":
        r = ocr.read(path, lang=lang)
        page = Page(1, r.text, "ocr" if r.ok else "empty", r.confidence, r.preprocessing)
        return Document(path=path, kind="image", pages=[page], ok=r.ok, error=r.error)
    if kind == "text":
        with open(path, encoding="utf-8", errors="replace") as fh:
            return Document(path=path, kind="text", pages=[Page(1, fh.read(), "text-layer")])
    return Document(path=path, kind="unknown", ok=False,
                    error=f"unrecognised extension {os.path.splitext(path)[1]!r}; "
                          f"known: {sorted(IMAGE_EXT | TEXT_EXT | PDF_EXT)}")


def describe() -> str:
    return f"documents: pdf (text layer, OCR only for scans), images ({ocr.describe()}), text."
