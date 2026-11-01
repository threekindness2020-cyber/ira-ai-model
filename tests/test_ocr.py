"""OCR and document reading.

The pipeline is tested with a STUB engine so the assertions are deterministic and the suite runs on a
machine with no OCR installed — which is most machines. One conditional test does a real read when a
real engine is present, and skips honestly when it is not, because an OCR test that silently passes
with no engine is worse than no test.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from ira_ai import documents, ocr

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
STUB_TEXT = "The packing cache was rebuilt on every resume."


def _stub(img, lang="eng"):
    """A backend that returns a fixed string, so the layer around it can be tested exactly."""
    return STUB_TEXT, 0.87


def _with_stub(fn):
    saved = dict(ocr.BACKENDS)
    ocr.BACKENDS.clear()
    ocr.register_backend("stub", _stub)
    try:
        return fn()
    finally:
        ocr.BACKENDS.clear()
        ocr.BACKENDS.update(saved)


def _render(text=STUB_TEXT, size=40, path="/tmp/_ocr_test.png"):
    img = Image.new("RGB", (900, size * 3), "white")
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype(FONT, size)
    except Exception:
        f = ImageFont.load_default()
    d.text((20, 20), text, fill="black", font=f)
    img.save(path)
    return path


# --- the layer, with a stub engine -------------------------------------------------
def test_a_stub_engine_drives_the_whole_path():
    def run():
        r = ocr.read(_render())
        assert r.ok and r.text == STUB_TEXT, r.as_dict()
        assert r.engine == "stub" and r.confidence == 0.87
        assert r.preprocessing, "no preprocessing notes recorded"
        return True
    assert _with_stub(run)


def test_no_engine_is_an_answer_not_an_empty_string():
    """An empty result and a missing engine are different answers and must be distinguishable."""
    saved = dict(ocr.BACKENDS)
    ocr.BACKENDS.clear()
    try:
        r = ocr.read(_render())
        assert r.ok is False
        assert "tesseract" in r.error.lower() or "engine" in r.error.lower(), r.error
    finally:
        ocr.BACKENDS.update(saved)


def test_an_engine_that_raises_is_reported_not_propagated():
    def boom(img, lang="eng"):
        raise RuntimeError("engine exploded")

    def run():
        r = ocr.read(_render())
        assert r.ok is False and "engine exploded" in r.error
        return True
    saved = dict(ocr.BACKENDS)
    ocr.BACKENDS.clear()
    ocr.register_backend("boom", boom)
    try:
        assert run()
    finally:
        ocr.BACKENDS.clear()
        ocr.BACKENDS.update(saved)


def test_an_unknown_engine_is_refused_by_name():
    def run():
        r = ocr.read(_render(), engine="nosuch")
        assert r.ok is False and "nosuch" in r.error
        return True
    assert _with_stub(run)


def test_a_missing_file_is_reported():
    def run():
        r = ocr.read("/tmp/definitely-not-here.png")
        assert r.ok is False and "FileNotFoundError" in r.error
        return True
    assert _with_stub(run)


# --- cleaning ----------------------------------------------------------------------
def test_hyphenated_line_breaks_are_rejoined():
    assert ocr.clean("pack-\ning") == "packing"


def test_curly_quotes_and_dashes_are_normalised():
    out = ocr.clean("\u201cit\u2019s here\u201d \u2014 really")
    assert out == '"it\'s here" - really', out


def test_ragged_spacing_is_collapsed():
    assert ocr.clean("too    many      spaces") == "too many spaces"


def test_a_line_of_pure_noise_is_dropped():
    out = ocr.clean("real line\n  ~~~\nsecond line")
    assert "~~~" not in out and "real line" in out and "second line" in out


def test_clean_does_not_invent_words():
    """No dictionary correction: 'teh' stays 'teh', because guessing changes meaning."""
    assert ocr.clean("teh cache") == "teh cache"


def test_clean_of_nothing_is_empty():
    assert ocr.clean("") == "" and ocr.clean(None) == ""


# --- preprocessing -----------------------------------------------------------------
def test_otsu_separates_the_two_populations():
    """The property that matters is the SPLIT, not where in the gap the number lands: with two
    perfectly balanced spikes every threshold between them scores identically, so asserting a range
    would be asserting something Otsu does not promise."""
    img = Image.new("L", (100, 100), 20)
    for x in range(50, 100):
        for y in range(100):
            img.putpixel((x, y), 230)
    t = ocr.otsu_threshold(img)
    dark = {v for v in img.getdata() if v <= t}
    light = {v for v in img.getdata() if v > t}
    assert dark == {20} and light == {230}, (t, dark, light)


def test_binarise_produces_only_black_and_white():
    out = ocr.binarise(_render().__class__ and Image.open(_render()))
    assert set(out.convert("L").getdata()) <= {0, 255}


def test_upscale_leaves_a_large_image_alone():
    big = Image.new("L", (400, 1200), 255)
    assert ocr.upscale(big).size == big.size


def test_upscale_enlarges_a_small_image():
    small = Image.new("L", (200, 100), 255)
    assert ocr.upscale(small).height > 100


def test_the_pixel_ceiling_is_enforced():
    """An engine that resizes internally must never be handed an image it cannot allocate."""
    huge = Image.new("L", (4000, 4000), 255)
    out = ocr.fit_pixels(huge, limit=1_000_000)
    assert out.width * out.height <= 1_000_000, (out.width, out.height)


def test_skew_is_estimated_and_corrected():
    path = _render(size=44)
    rotated = Image.open(path).rotate(3.0, resample=Image.BICUBIC, fillcolor=255)
    angle = ocr.estimate_skew(ocr.to_gray(rotated))
    assert abs(abs(angle) - 3.0) <= 1.5, angle


def test_preprocess_reports_what_it_did():
    img = Image.open(_render())
    out, notes = ocr.preprocess(img)
    assert notes and any("binarise" in n for n in notes), notes


def test_the_engine_profile_is_respected():
    """Tesseract wants binarised pages; a learned detector wants the colour picture."""
    assert ocr.profile_for("tesseract")["binarise_it"] is True
    assert ocr.profile_for("rapidocr")["binarise_it"] is False


# --- documents ---------------------------------------------------------------------
def _pdf_with_text(path="/tmp/_layer.pdf"):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "The packing cache was rebuilt on every resume.", fontsize=14)
    doc.save(path)
    doc.close()
    return path


def test_a_pdf_text_layer_is_never_ocrd():
    d = documents.read(_pdf_with_text())
    assert d.ok and d.kind == "pdf"
    assert d.pages[0].route == "text-layer"
    assert d.ocr_pages == 0 and d.confidence == 1.0
    assert "packing cache" in d.text


def test_a_pdf_without_a_text_layer_is_not_reported_as_text():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(60, 60, 200, 200), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save("/tmp/_scan.pdf")
    doc.close()
    d = documents.read("/tmp/_scan.pdf")
    assert d.text == ""
    assert d.pages[0].route in ("ocr", "empty")


def test_a_text_file_is_read_directly():
    p = "/tmp/_doc.txt"
    open(p, "w").write("hello from a text file")
    d = documents.read(p)
    assert d.kind == "text" and "hello" in d.text


def test_an_unknown_extension_is_refused():
    p = "/tmp/_doc.unknownext"
    open(p, "w").write("content")
    d = documents.read(p)
    assert d.ok is False and "unrecognised" in d.error, d.error


def test_a_missing_document_is_reported():
    d = documents.read("/tmp/nope.pdf")
    assert d.ok is False and "no such file" in d.error


def test_the_document_reports_its_own_route_counts():
    d = documents.read(_pdf_with_text())
    payload = d.as_dict()
    assert payload["pages"] == 1 and payload["ocr_pages"] == 0 and payload["chars"] > 0


# --- a real engine, when there is one ----------------------------------------------
def test_a_real_engine_reads_rendered_text():
    """A skip is a green that proves nothing. In CI, IRA_REQUIRE_OCR=1 makes the skip a FAILURE, so
    the run that claims to verify OCR has to have actually verified it."""
    required = os.environ.get("IRA_REQUIRE_OCR") == "1"
    real = [b for b in ocr.backends() if b != "stub"]
    if not real:
        if required:
            raise AssertionError("IRA_REQUIRE_OCR=1 but no OCR engine is installed — "
                                 "this run would have passed without testing anything")
        print("        (no OCR engine installed — skipping the real read)")
        return
    r = ocr.read(_render("The cache was rebuilt"))
    if not r.ok:
        # The engine is installed but could not run (memory, missing model). Say so; do not pass
        # silently and do not fail the suite for an environment limit.
        if required:
            raise AssertionError(f"IRA_REQUIRE_OCR=1 but the engine could not run: {r.error[-200:]}")
        print(f"        (engine {r.engine} could not run: {r.error[-90:]})")
        return
    assert "cache" in r.text.lower(), r.text


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run_all())
