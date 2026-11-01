"""OCR — reading text out of pictures, with the parts that actually decide whether it works.

The engine is not the hard part. Tesseract exists, it is free, and it is one `apt install` away. What
decides whether OCR output is usable is everything around it: **preprocessing** (small text fails,
skewed text fails, low contrast fails), **cleaning** (an engine's raw output is full of hyphen breaks
and stray punctuation), and **honesty about absence** (a caller must be told there is no engine
rather than handed an empty string that looks like "no text in this image").

So this module is a small layer with a pluggable backend:

  * `register_backend(name, fn)` — an engine is a function taking a PIL image and returning
    `(text, confidence)`. Tesseract is registered automatically when its binary is on PATH.
  * `preprocess(img)` — grayscale, upscale, autocontrast, Otsu binarise, deskew. Each step is here
    because it moves the accuracy, not because a tutorial said so.
  * `read(path_or_image)` — preprocess, run the first available engine, clean, and report which
    engine produced the text and how confident it was.
  * `clean(text)` — repair the artefacts OCR actually produces: hyphenated line breaks, ragged
    spacing, quotes and dashes.

No engine installed is a first-class answer: `available()` is False, `read()` returns `ok=False`
with the install command in `error`, and nothing pretends otherwise.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

#: name -> callable(image: PIL.Image, lang: str) -> (text: str, confidence: float)
BACKENDS: dict = {}

#: Engine instances are expensive and hold model weights; one per process.
_RAPID = None


@dataclass
class OCRResult:
    text: str = ""
    confidence: float = 0.0
    engine: str = ""
    lang: str = "eng"
    ok: bool = True
    error: str = ""
    preprocessing: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"text": self.text, "confidence": round(self.confidence, 4), "engine": self.engine,
                "lang": self.lang, "ok": self.ok, "error": self.error,
                "preprocessing": list(self.preprocessing)}


# ---------------------------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------------------------
def register_backend(name: str, fn) -> None:
    BACKENDS[name] = fn


def _tesseract_backend(img: Image.Image, lang: str = "eng"):
    """Run the tesseract binary directly — no pytesseract, so there is one dependency fewer.

    TSV output gives per-word confidence, which is what makes `confidence` a measurement rather than
    a vibe.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.png")
        img.save(src)
        proc = subprocess.run(["tesseract", src, "stdout", "-l", lang, "--psm", "3", "tsv"],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or "tesseract failed").strip()[:300])
        rows = [r.split("\t") for r in proc.stdout.splitlines()[1:] if r.strip()]
    words, confs = [], []
    for r in rows:
        if len(r) < 12:
            continue
        word, conf = r[11].strip(), r[10]
        if word:
            words.append(word)
            try:
                c = float(conf)
                if c >= 0:
                    confs.append(c)
            except ValueError:
                pass
    text = " ".join(words)
    confidence = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return text, confidence


def _rapidocr_backend(img: Image.Image, lang: str = "eng"):
    """RapidOCR — ONNX models, installed with pip, no system package and no network at read time.

    This is the fallback for machines where nobody can `apt install` (a container without root, a
    pod, a phone build). It is heavier to install than tesseract and lighter than a torch OCR stack.
    """
    import tempfile
    global _RAPID
    if _RAPID is None:
        # ONE THREAD. onnxruntime's default thread pool asked for an arena this pod could not give
        # and every read failed with std::bad_alloc — 308 MB RSS with 2 GB free, which looked like a
        # memory limit and was actually a thread-arena one. With OMP_NUM_THREADS=1 it reads cleanly.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("ORT_NUM_THREADS", "1")
        # ONE engine, created once. Building a RapidOCR per call reloads the ONNX models every time
        # and exhausted this pod's memory (std::bad_alloc from inside onnxruntime) after a handful
        # of reads — a leak that looks like a flaky engine.
        from rapidocr_onnxruntime import RapidOCR
        _RAPID = RapidOCR()
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.png")
        img.save(src)
        result, _ = _RAPID(src)
    if not result:
        return "", 0.0
    texts, scores = [], []
    for row in result:
        if len(row) >= 3:
            texts.append(str(row[1]))
            try:
                scores.append(float(row[2]))
            except (TypeError, ValueError):
                pass
    return " ".join(texts), (sum(scores) / len(scores) if scores else 0.0)


if shutil.which("tesseract"):
    register_backend("tesseract", _tesseract_backend)
try:                                    # registered only if it is actually installed
    import rapidocr_onnxruntime      # noqa: F401
    register_backend("rapidocr", _rapidocr_backend)
except Exception:
    pass


def backends() -> list:
    return sorted(BACKENDS)


def available() -> bool:
    return bool(BACKENDS)


INSTALL_HINT = ("no OCR engine available. Install one with: "
                "`sudo apt-get install -y tesseract-ocr` (and `tesseract-ocr-hin` for Hindi), "
                "or register your own with ocr.register_backend(name, fn).")


# ---------------------------------------------------------------------------------------------
# preprocessing — each step earns its place
# ---------------------------------------------------------------------------------------------
def to_gray(img: Image.Image) -> Image.Image:
    return img.convert("L") if img.mode != "L" else img


def upscale(img: Image.Image, min_height: int = 1000, max_scale: float = 3.0) -> Image.Image:
    """Small text is the single most common reason OCR fails. Tesseract wants roughly 300 DPI.

    Capped, because upscaling a large image costs time and buys nothing.
    """
    if img.height >= min_height:
        return img
    scale = min(max_scale, min_height / max(1, img.height))
    if scale <= 1.05:
        return img
    return img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)


def otsu_threshold(gray: Image.Image) -> int:
    """Otsu's method on the actual histogram — between-class variance maximised."""
    hist = np.array(gray.histogram(), dtype=float)[:256]
    total = hist.sum()
    if total == 0:
        return 128
    p = hist / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom == 0] = 1e-12
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    return int(np.argmax(sigma_b))


def binarise(img: Image.Image, threshold: int | None = None) -> Image.Image:
    gray = to_gray(img)
    t = otsu_threshold(gray) if threshold is None else threshold
    return gray.point(lambda v: 255 if v > t else 0, mode="L")


def estimate_skew(gray: Image.Image, limit: float = 8.0, step: float = 0.5) -> float:
    """Estimate rotation by the angle that makes the horizontal projection profile sharpest.

    A page of text has strong horizontal structure; when it is rotated, that structure smears. The
    angle with the highest variance in row sums is the upright one.
    """
    small = gray.resize((min(600, gray.width), min(600, gray.height)), Image.LANCZOS)
    best_angle, best_score = 0.0, -1.0
    angle = -limit
    while angle <= limit:
        rotated = small.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
        rows = np.array(rotated, dtype=float).sum(axis=1)
        score = float(np.var(np.diff(rows)))
        if score > best_score:
            best_angle, best_score = angle, score
        angle += step
    return best_angle if abs(best_angle) >= step else 0.0


def deskew(img: Image.Image) -> tuple:
    angle = estimate_skew(to_gray(img))
    if angle == 0.0:
        return img, 0.0
    return img.rotate(angle, resample=Image.BICUBIC, fillcolor=255, expand=True), angle


#: Engines want different pictures. Tesseract is a classic binarising OCR and does its best work on a
#: clean, deskewed, ~300 DPI black-on-white page. RapidOCR is a learned detector trained on natural
#: colour photographs: binarising its input throws away the gradients it relies on, and pre-upscaling
#: is not just useless — it resizes internally to a fixed max side, so a big input costs memory for
#: nothing. Measured on three rendered pages: rapidocr scored 0.993 without preprocessing and 0.000
#: with the tesseract pipeline. One universal pipeline was the bug.
PROFILES = {
    "tesseract": {"upscale_to": 1000, "binarise_it": True, "skew": True, "autocontrast": True},
    "rapidocr": {"upscale_to": 0, "binarise_it": False, "skew": False, "autocontrast": False},
}
DEFAULT_PROFILE = {"upscale_to": 1000, "binarise_it": True, "skew": True, "autocontrast": True}

#: A hard ceiling on pixels handed to an engine. RapidOCR internally resizes to (736, 4992) and the
#: float64 copy of that is 84 MB — which is how a memory error surfaced from inside a dependency
#: rather than from anything this module did wrong. Fitting first keeps the failure out of the engine.
MAX_PIXELS = 4_000_000


def fit_pixels(img: Image.Image, limit: int = MAX_PIXELS) -> Image.Image:
    if img.width * img.height <= limit:
        return img
    scale = (limit / (img.width * img.height)) ** 0.5
    return img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                      Image.LANCZOS)


def profile_for(engine: str) -> dict:
    return dict(PROFILES.get(engine, DEFAULT_PROFILE))


def preprocess(img: Image.Image, *, binarise_it: bool = True, skew: bool = True,
               upscale_to: int = 1000, autocontrast: bool = True) -> tuple:
    """The pipeline. Returns (image, notes) — the notes say what was done, so a bad read is debuggable."""
    notes = []
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
        notes.append("converted to RGB")
    before = img.size
    img = fit_pixels(img)
    if img.size != before:
        notes.append(f"fitted {before[0]}x{before[1]} -> {img.size[0]}x{img.size[1]}")
    if upscale_to:
        before = img.size
        img = upscale(img, min_height=upscale_to)
        if img.size != before:
            notes.append(f"upscaled {before[0]}x{before[1]} -> {img.size[0]}x{img.size[1]}")
    if not (binarise_it or skew or autocontrast):
        return img, notes or ["passed through untouched"]
    gray = to_gray(img)
    if autocontrast:
        gray = ImageOps.autocontrast(gray)
        notes.append("autocontrast")
    if skew:
        gray, angle = deskew(gray)
        if angle:
            notes.append(f"deskewed {angle:+.1f}deg")
    if binarise_it:
        gray = binarise(gray)
        notes.append("otsu binarise")
    return gray, notes


# ---------------------------------------------------------------------------------------------
# cleaning
# ---------------------------------------------------------------------------------------------
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_SPACES = re.compile(r"[ \t]{2,}")
_LONE_PUNCT = re.compile(r"^\s*[^\w\s]{1,3}\s*$")


def clean(text: str) -> str:
    """Repair what OCR actually gets wrong, and nothing more.

    Deliberately conservative: no dictionary correction and no `rn`->`m` guessing, because those
    change meaning. This fixes layout artefacts, which are unambiguous.
    """
    if not text:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = _HYPHEN_BREAK.sub(r"\1\2", out)                 # "pack-\ning" -> "packing"
    out = out.replace("\u2019", "'").replace("\u2018", "'")
    out = out.replace("\u201c", '"').replace("\u201d", '"')
    out = out.replace("\u2013", "-").replace("\u2014", "-")
    lines = []
    for line in out.split("\n"):
        s = _SPACES.sub(" ", line).strip()
        if s and _LONE_PUNCT.match(s):                    # a line of nothing but noise
            continue
        lines.append(s)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


# ---------------------------------------------------------------------------------------------
# the entry point
# ---------------------------------------------------------------------------------------------
def _as_image(src) -> Image.Image:
    if isinstance(src, Image.Image):
        return src
    if not os.path.exists(str(src)):
        raise FileNotFoundError(str(src))
    return Image.open(str(src))


def read(src, *, lang: str = "eng", engine: str = "", preprocess_it="auto") -> OCRResult:
    """Read text from an image path or a PIL image.

    Returns `ok=False` with a reason rather than an empty string when there is no engine — an empty
    result and a missing engine are different answers and the caller needs to tell them apart.
    """
    if not BACKENDS:
        return OCRResult(ok=False, error=INSTALL_HINT, lang=lang)
    name = engine or backends()[0]
    if name not in BACKENDS:
        return OCRResult(ok=False, engine=name, lang=lang,
                         error=f"unknown engine {name!r}; have {backends()}")
    try:
        img = _as_image(src)
    except Exception as e:
        return OCRResult(ok=False, engine=name, lang=lang, error=f"{type(e).__name__}: {e}")
    notes = []
    try:
        if preprocess_it == "auto":
            img, notes = preprocess(img, **profile_for(name))
        elif preprocess_it:
            img, notes = preprocess(img)
        text, conf = BACKENDS[name](img, lang)
    except Exception as e:
        return OCRResult(ok=False, engine=name, lang=lang, preprocessing=notes,
                         error=f"{type(e).__name__}: {e}")
    return OCRResult(text=clean(text), confidence=float(conf), engine=name, lang=lang,
                     ok=True, preprocessing=notes)


def describe() -> str:
    if not BACKENDS:
        return INSTALL_HINT
    return f"OCR ready: engines {backends()}, preprocessing on by default."
