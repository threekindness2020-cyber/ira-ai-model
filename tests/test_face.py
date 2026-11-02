"""Her face: an asset that exists, a description that does not drift, colours taken from the image."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from ira_ai import face, people
from ira_ai.skills import default_registry
from ira_ai.skills.face import SKILL


def test_every_asset_exists_and_opens():
    for kind in face.ASSETS:
        path = face.asset(kind)
        assert os.path.exists(path), path
        with Image.open(path) as im:
            im.verify()


def test_assets_are_inside_the_python_package_for_wheel_installs():
    package_dir = os.path.dirname(face.__file__)
    assert os.path.commonpath([face.asset("full"), package_dir]) == package_dir
    assert os.path.isdir(os.path.join(package_dir, "assets"))
    # The repository-level copies are kept in sync for source-tree tooling;
    # package-local copies are the ones included in wheels.
    repo_assets = os.path.join(os.path.dirname(package_dir), "assets")
    filenames = set(face.ASSETS.values()) | {name for person in people.PEOPLE.values() for name in person.assets.values()}
    for filename in filenames:
        with open(os.path.join(package_dir, "assets", filename), "rb") as packaged:
            with open(os.path.join(repo_assets, filename), "rb") as source:
                assert packaged.read() == source.read(), f"stale packaged asset: {filename}"


def test_the_sizes_are_what_the_ui_needs():
    assert face.size("full")[0] >= 512 and face.size("full")[1] >= 512
    assert face.size("round") == (512, 512)
    assert face.size("avatar") == (128, 128)


def test_the_round_asset_really_is_round():
    """A circular crop with opaque corners is a square with a circle drawn on it."""
    with Image.open(face.asset("round")) as im:
        rgba = im.convert("RGBA")
    assert rgba.getpixel((0, 0))[3] == 0, "top-left corner is opaque"
    assert rgba.getpixel((511, 511))[3] == 0, "bottom-right corner is opaque"
    assert rgba.getpixel((256, 256))[3] == 255, "centre is transparent"


def test_the_description_is_stable_and_true():
    a, b = face.describe(), face.describe()
    assert a == b and len(a) > 60
    assert "hair" in a.lower() and "eyes" in a.lower()


def test_the_short_description_is_actually_short():
    assert len(face.describe(short=True)) < 200


def test_the_palette_comes_from_the_picture():
    pal = face.palette()
    assert 3 <= len(pal) <= 6
    assert all(c.startswith("#") and len(c) == 7 for c in pal), pal
    assert len(set(pal)) == len(pal), "duplicate colours in the palette"


def test_the_palette_changes_with_the_asset():
    """If it did not, it was not computed from the image."""
    assert face.palette("avatar") != face.palette("full") or face.palette("round") != face.palette("full")


def test_an_unknown_asset_kind_is_refused():
    try:
        face.asset("sideways")
    except KeyError:
        return
    raise AssertionError("an unknown kind returned a path")


def test_provenance_is_recorded():
    """A likeness with no stated origin cannot be replaced honestly later."""
    assert face.PROVENANCE.get("source") and face.PROVENANCE.get("authorship")


def test_the_skill_answers_the_question():
    out = SKILL.handler({"op": "full"})
    assert "hair" in out.lower()
    assert SKILL.postcondition(out)


def test_the_registry_routes_appearance_questions_to_her_face():
    reg = default_registry()
    for q in ("what do you look like?", "what colour is your hair?", "show me your face"):
        got = reg.route(q)
        assert got is not None and got.name == "face", (q, got and got.name)


def test_the_registry_gate_still_passes_with_the_new_skill():
    rep = default_registry().report()
    assert rep["failures"] == [], rep["failures"]
    assert rep["skills"] >= 9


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
