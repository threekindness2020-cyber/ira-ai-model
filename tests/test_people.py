"""The people in her world: assets that exist, one description each, colours from the picture."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from ira_ai import imagery, people
from ira_ai.skills import default_registry
from ira_ai.skills.people import SKILL


def test_aryan_is_recorded():
    p = people.person("aryan")
    assert p.name == "Aryan"
    assert p.role and p.description and p.short


def test_every_asset_exists_and_opens():
    for kind in people.person().assets:
        path = people.asset("aryan", kind)
        assert os.path.exists(path), path
        with Image.open(path) as im:
            im.verify()


def test_the_round_asset_really_is_round():
    assert imagery.is_round(people.asset("aryan", "round"))


def test_the_description_is_stable():
    a, b = people.describe(), people.describe()
    assert a == b and len(a) > 60


def test_the_palette_comes_from_the_picture():
    pal = people.palette()
    assert 3 <= len(pal) <= 6
    assert all(c.startswith("#") and len(c) == 7 for c in pal), pal
    assert len(set(pal)) == len(pal)


def test_his_palette_differs_from_hers():
    """If they matched, the palette was not computed from the image."""
    from ira_ai import face
    assert people.palette() != face.palette()


def test_provenance_is_recorded():
    prov = people.person().provenance
    assert prov.get("source") and prov.get("style")


def test_an_unknown_person_is_refused():
    try:
        people.person("nobody")
    except KeyError:
        return
    raise AssertionError("an unknown person returned a record")


def test_an_unknown_asset_kind_is_refused():
    try:
        people.asset("aryan", "sideways")
    except KeyError:
        return
    raise AssertionError("an unknown kind returned a path")


def test_the_skill_answers_and_the_registry_routes_to_it():
    out = SKILL.handler({"op": "look"})
    assert SKILL.postcondition(out)
    reg = default_registry()
    for q in ("who is Aryan?", "what does Aryan look like?", "who made you"):
        got = reg.route(q)
        assert got is not None and got.name == "people", (q, got and got.name)


def test_her_own_face_still_routes_to_her_face():
    got = default_registry().route("what do you look like?")
    assert got is not None and got.name == "face"


def test_the_registry_gate_still_passes():
    rep = default_registry().report()
    assert rep["failures"] == [], rep["failures"]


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
